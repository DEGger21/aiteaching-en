#!/usr/bin/env bash
# Use the course MindSpore environment and keep all paths relative to this lab.
set -e
cd "$(dirname "$0")"
source /usr/local/Ascend/ascend-toolkit/set_env.sh

echo "[1/4] Checking the PCB dataset and pretrained weights"
if [[ -f LAB2-data.zip ]]; then
    python extract_data.py LAB2-data.zip
else
    if [[ ! -f LAB2.zip ]]; then
        wget -c -q --show-progress -i download-url.txt -O LAB2.zip.part || {
            echo "Download failed. Ask your instructor for a fresh OBS link or LAB2-data.zip." >&2
            exit 1
        }
        mv LAB2.zip.part LAB2.zip
    fi
    python extract_data.py
fi

echo "[2/4] Preparing the six-class dataset"
if [[ -f pcb_demo/train.txt && -f pcb_demo/val.txt && -f pcb_demo/annotations/instances_val2017.json ]]; then
    echo "Reusing the prepared images and labels in pcb_demo/"
else
    python ../console.py prepare_pcb.py
fi

cd mindyolo-master
echo "[3/4] Checking MindYOLO dependencies"
python -m pip install --disable-pip-version-check -q -r requirements.txt

echo "[4/4] Training for up to 500 epochs with validation after each epoch"
echo "Press Ctrl+C after a validation result to end the demonstration early."
exec python ../../console.py train.py --config ../pcb_train.yaml
