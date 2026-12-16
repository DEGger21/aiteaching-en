# Day 1 · Image recognition, object detection and sentiment analysis

[Repository home](../README.md) · [ModelArts setup](../modelarts-guide.md)

The three labs explore different prediction tasks. In Lab 1, a model assigns one label to an image. In Lab 2, it locates and labels individual defects. In Lab 3, it reads a sequence of words and predicts the sentiment of a review.

Open each lab guide in order. Its first command takes you to the correct folder in the ModelArts terminal. Run the remaining commands in that same terminal.

| Lab | What you will do | What to check |
| --- | --- | --- |
| [1 · Oracle bone script recognition](lab1/README.md) | Train a LeNet convolutional network on the Oracle-MNIST images included in the repository. | Compare batch loss during training with test accuracy after each epoch. |
| [2 · PCB defect detection](lab2/README.md) | Use the included MindYOLO code to detect defects on printed circuit boards. The lab guide explains how to extract only the data and weights from the OBS archive. | Save the checkpoint path, then validate the model and read average precision (AP) and average recall (AR). |
| [3 · Movie review sentiment](lab3/README.md) | Use GloVe word vectors and a bidirectional LSTM to classify IMDB reviews as positive or negative. | Compare validation loss across epochs and check the prediction for “This film is terrible” after the best checkpoint is loaded. |

## What does `console.py` do?

[`console.py`](console.py) starts the lab script and formats its terminal output. It uses the same Python interpreter and working directory, forwards the script arguments, and leaves the model, training settings and saved files unchanged. The display uses only the Python standard library.

For example, after downloading and extracting the data in [Lab 3](lab3/README.md), run the complete script with the formatted display.

```bash
cd /home/ma-user/work/aiteaching-en/day1/lab3
python ../console.py devide_dataset_example.py
```

Here, `../console.py` points to the shared display one folder above `lab3/`. The second filename, `devide_dataset_example.py`, is the experiment itself. From a nested folder such as `lab1/oracle-mnist-master/`, the path to the display is `../../console.py`.

## Reading the output

- **TRAIN** shows the epoch, step and loss. **VALID** shows validation loss and accuracy in Lab 3.
- **EVAL** highlights evaluation output in Labs 1 and 2. **SAVE** marks the checkpoint path to copy in Lab 2.
- **RESULT** highlights the final prediction in Lab 3. **DONE** shows elapsed time. If the script fails, **STOPPED** shows its exit code. Check the preceding messages for the cause.

To disable colors, set `NO_COLOR=1` before the command. To see the original output, omit the path to `console.py`. For example, from `lab3/` you can run `python devide_dataset_example.py` directly.
