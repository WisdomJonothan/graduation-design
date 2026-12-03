set -e
umask 077
mkdir -p /homeB/wujiaheng/masquant-data/ScienceQA-69dd4d6
cd /homeB/wujiaheng/masquant-data/ScienceQA-69dd4d6
u='https://huggingface.co/datasets/lmms-lab/ScienceQA/resolve/69dd4d6b67373d38f96a5badd5d24d0eb5bcdc50/ScienceQA-FULL/test-00000-of-00001.parquet'
curl --retry 2 --connect-timeout 10 --max-time 600 -fsSL "$u" -o scienceqa-test.partial
echo 'b18566b03869afa7235adbfdd6fec4d1e88db829c3e8898375311729870eb0a9  scienceqa-test.partial' | sha256sum -c -
mv -n scienceqa-test.partial scienceqa-test.parquet
