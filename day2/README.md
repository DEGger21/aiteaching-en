# Day 2 · Generation, translation and fine-tuning

[Course home](../README.md) · [ModelArts setup](../modelarts-guide.md)

Use the default MindSpore terminal and run one lab at a time on the Ascend NPU. Open a guide below and start with its `cd` command.

| Lab | Data and initial weights | Training schedule | What to compare |
| --- | --- | --- | --- |
| [4 · Cartoon avatars](lab4/README.md) | Download 70,171 face images from MindSpore. | 10 epochs | Compare early and late image grids alongside both loss curves. |
| [5 · German to English](lab5/README.md) | The repository includes the Multi30K sentence pairs. | 7 epochs | Compare validation losses, the model translation and the reference sentence. |
| [6 · Dialogue fine-tuning](lab6/README.md) | Extract the included dialogue data and adapter. Download the DeepSeek base model from ModelScope. | 3 epochs | Compare the logged losses and read the model's reply to a question in Chinese. |

## Data preparation

From a lab folder, `python ../prepare_data.py` checks the files needed for that lab. It reuses local data and verifies the downloaded archives and model files against their SHA-256 hashes. Keep the generated data, weights and outputs on the server. The repository excludes them from Git.

## Reading the terminal

[console.py](console.py) runs the lab script with the current Python interpreter, forwards its arguments and formats its output. The model, optimizer and number of epochs come from the lab script.

- **WAIT** shows elapsed time in an interactive terminal. The first graph compilation can take several minutes.
- **BUSY** means the new command did not start. On ModelArts, the console reserves the NPU across Day 2 terminals from startup through exit. It also checks `npu-smi info` for other active processes. Wait for the current job to finish, then repeat your command.
- **TRAIN** and **VALID** advance only when the script reports a batch or optimizer step. Some scripts log at intervals, so progress can jump.
- **DONE** indicates a clean exit. **STOPPED** marks an interruption or error. A partial run can show completed measurements without a final prediction.

Set `NO_COLOR=1` to disable color. To keep a separate copy of the original output, place `--raw-log session.log` before the script name. Choose a new filename for each run. Redirected output uses plain text with fewer progress lines.
