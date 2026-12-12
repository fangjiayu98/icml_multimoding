$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python evaluate.py --dataset all --seed all --device auto @args
