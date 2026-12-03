param([ValidateRange(1, 20)][int] $Parallel = 12)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$root = $PSScriptRoot
$revision = '66285546d2b821cf421d4f5eb2576359d3770cd3'
$hf = "https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/resolve/$revision"
$ms = 'https://www.modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct/resolve/master'
$checkpoint = Join-Path $root 'models/Qwen2.5-VL-3B-Instruct'
$cache = Join-Path $env:LOCALAPPDATA 'MASQuant-fp16-cache/66285546'
New-Item -ItemType Directory -Force -Path $checkpoint, $cache | Out-Null
$shards = @(
    @{Name='model-00001-of-00002.safetensors'; Dir=$checkpoint; Bytes=3982649232L; Sha='41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8'},
    @{Name='model-00002-of-00002.safetensors'; Dir=$cache; Bytes=3526688744L; Sha='365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4'}
)
$chunkSize = 32MB
$chunks = foreach ($shard in $shards) {
    $file = Join-Path $shard.Dir $shard.Name
    if (Test-Path -LiteralPath $file) { continue }
    $part = "$file.part"
    $have = if (Test-Path -LiteralPath $part) { (Get-Item -LiteralPath $part).Length } else { 0L }
    while ($have -lt $shard.Bytes) {
        $end = [Math]::Min($shard.Bytes - 1, ($have - ($have % $chunkSize)) + $chunkSize - 1)
        [pscustomobject]@{
            Name = $shard.Name
            From = $have
            To = $end
            Total = $shard.Bytes
            Path = "$file.range-$have-$end"
        }
        $have = $end + 1
    }
}
# Interleave the two official endpoints. The pinned Hugging Face SHA-256 is the
# authority for each fully assembled shard.
$chunks | Sort-Object From | ForEach-Object -Parallel {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'
    $chunk = $_
    $length = $chunk.To - $chunk.From + 1
    if ((Test-Path -LiteralPath $chunk.Path) -and (Get-Item -LiteralPath $chunk.Path).Length -eq $length) {
        return
    }
    $range = "bytes=$($chunk.From)-$($chunk.To)"
    $contentRange = "bytes $($chunk.From)-$($chunk.To)/$($chunk.Total)"
    $sources = @($using:ms, $using:hf)
    if (($chunk.From -band 32MB) -ne 0) { [array]::Reverse($sources) }
    foreach ($source in $sources) {
        try {
            $uri = "$source/$($chunk.Name)?part=$($chunk.From)-$($chunk.To)"
            $response = Invoke-WebRequest -Uri $uri -Headers @{Range=$range} -OutFile "$($chunk.Path).tmp" -PassThru -TimeoutSec 240 -OperationTimeoutSeconds 240
            if ($response.StatusCode -ne 206 -or $response.Headers['Content-Range'] -ne $contentRange -or
                (Get-Item -LiteralPath "$($chunk.Path).tmp").Length -ne $length) {
                throw "Unexpected HTTP range response for $range"
            }
            Move-Item -LiteralPath "$($chunk.Path).tmp" -Destination $chunk.Path -Force
            Write-Output "$($chunk.Name) $range"
            return
        } catch {
            Write-Warning "$($chunk.Name) $range $($_.Exception.Message)"
        }
    }
    throw "Both sources failed for $($chunk.Name) $range"
} -ThrottleLimit $Parallel

foreach ($shard in $shards) {
    $file = Join-Path $shard.Dir $shard.Name
    if (-not (Test-Path -LiteralPath $file)) {
        $part = "$file.part"
        $stream = [IO.File]::Open($part, 'Append', 'Write', 'None')
        try {
            foreach ($chunk in ($chunks | Where-Object Name -eq $shard.Name | Sort-Object From)) {
                if ($stream.Length -ne $chunk.From -or -not (Test-Path -LiteralPath $chunk.Path)) {
                    throw "Incomplete shard at byte $($stream.Length)"
                }
                $input = [IO.File]::OpenRead($chunk.Path)
                try { $input.CopyTo($stream) } finally { $input.Dispose() }
                Remove-Item -LiteralPath $chunk.Path
            }
        } finally {
            $stream.Dispose()
        }
        if ((Get-Item -LiteralPath $part).Length -ne $shard.Bytes -or
            (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $shard.Sha) {
            throw "Checkpoint size or SHA-256 mismatch: $part"
        }
        Move-Item -LiteralPath $part -Destination $file
    } elseif ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $shard.Sha) {
        throw "Checkpoint SHA-256 mismatch: $file"
    }
    Write-Output "Verified $file"
}
$target = Join-Path $cache $shards[1].Name
$link = Join-Path $checkpoint $shards[1].Name
if (-not (Test-Path -LiteralPath $link)) {
    New-Item -ItemType SymbolicLink -Path $link -Target $target | Out-Null
}

