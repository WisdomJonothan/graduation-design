"""Zero-point directional probes with exact baseline and hard-rank forward endpoints."""

from contextlib import contextmanager
import types

import torch


class RankProbe:
    def __init__(self, modules, full_bank, interventions):
        self.modules = dict(modules)
        self.interventions = interventions
        changed = set().union(*(set(row["changes"]) for row in interventions))
        if not changed <= self.modules.keys() or not changed <= full_bank.keys():
            raise ValueError("Missing live projection or mother CMC factors")
        first = self.modules[next(iter(changed))]
        self.gates = torch.nn.Parameter(torch.zeros(len(interventions), dtype=torch.float32, device=first.Lv.device))
        self.original = {}
        self.full = {}
        self.prefixes = {}
        self.baseline = {}
        self.checked_sums = set()
        for name in sorted(changed):
            module = self.modules[name]
            assert module.La is None and module.Ra is None
            self.original[name] = module.forward
            self.baseline[name] = module.Lv, module.Rv
            # Ordinary tensors are required for backward even if loading used inference mode.
            self.full[name] = tuple(full_bank[name][key].to(device=module.Lv.device, dtype=module.Lv.dtype).clone()
                                    for key in ("L", "R"))
            count = module.Lv.shape[1]
            left, right = self.full[name]
            assert torch.equal(module.Lv, left[:, :count]) and torch.equal(module.Rv, right[:count])
            choices = {index: row["rank_map"][name] for index, row in enumerate(interventions) if name in row["changes"]}
            if any(not 0 < rank <= left.shape[1] for rank in choices.values()):
                raise ValueError(f"Unavailable rank at {name}")
            self.prefixes[name] = {rank: (left[:, :rank].contiguous(), right[:rank].contiguous())
                                   for rank in {count, *choices.values()}}
            self._install(name, module, choices)

    def _install(self, name, module, choices):
        probe = self
        original = self.original[name]

        def forward(live, value, multi_modal_mask=None):
            products = []
            linear = live.fwd_func

            def capture(*args, **kwargs):
                result = linear(*args, **kwargs)
                products.append(result)
                return result

            live.fwd_func = capture
            try:
                base = original(value, multi_modal_mask)
            finally:
                live.fwd_func = linear
            assert len(products) == 3
            # Preserve the author's text + vision + audio summation order.
            main = products[2] + products[1] + products[0]
            mask = multi_modal_mask[1] if multi_modal_mask is not None and value.shape[1] != 1 else None
            if mask is None:
                mask = torch.zeros_like(value, dtype=torch.bool)
            image = live.get_masked_value(mask, value.to(torch.bfloat16)) / live.vision_smooth_scale
            if name not in probe.checked_sums:
                reconstructed = (main + ((image @ live.Lv) @ live.Rv).to(base.dtype)).to(base.dtype)
                if not torch.equal(reconstructed, base):
                    raise RuntimeError(f"Author projection summation changed at {name}")
                probe.checked_sums.add(name)
            deltas = {}
            result = base.float()
            for index, rank in choices.items():
                if rank not in deltas:
                    left, right = probe.prefixes[name][rank]
                    replacement = (main + ((image @ left) @ right).to(base.dtype)).to(base.dtype)
                    # At gate zero this derivative is sufficient; retain the baseline graph.
                    # Recompute on the current input at every layer; never replay a cached input.
                    deltas[rank] = (replacement.float() - base.float()).detach()
                result = result + probe.gates[index] * deltas[rank]
            return result.to(base.dtype)

        module.forward = types.MethodType(forward, module)

    def zero(self):
        with torch.no_grad():
            self.gates.zero_()
        self.gates.grad = None

    def activate(self, index):
        self.zero()
        with torch.no_grad():
            self.gates[index] = 1

    @contextmanager
    def hard(self, rank_map=None):
        """Temporarily use the original forward with actual hard factor prefixes."""
        installed = {}
        for name, original in self.original.items():
            module = self.modules[name]
            installed[name] = module.forward
            module.forward = original
            if rank_map is not None:
                rank = rank_map[name]
                module.Lv, module.Rv = self.prefixes[name][rank]
        try:
            yield
        finally:
            for name, forward in installed.items():
                module = self.modules[name]
                module.Lv, module.Rv = self.baseline[name]
                module.forward = forward
