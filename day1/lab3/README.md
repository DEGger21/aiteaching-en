# Lab 3: Sentiment Classification Based on Recurrent Neural Networks

[Back to Repository Home](../../README.md) · [Day 1 Lab Guide](../docs/AI-Principles-and-Applications-Lab-Guide-Day1.docx)

Build a MindSpore RNN / LSTM model with pretrained GloVe word embeddings to classify the sentiment of IMDB movie reviews.

## 1. Get Code and Data

The complete lab code, IMDB dataset, and GloVe word embeddings are provided via OBS. Run the following command in the lab server terminal to download the resource bundle:

```bash
wget "https://day1-lab3.obs.cn-southwest-2.myhuaweicloud.com:443/LAB3.zip?AccessKeyId=HSTAUTZN5IMI6IV4IE70&Expires=1792832066&x-obs-security-token=hQljbi1lYXN0LTMBAAAFh0hTVEFVVFpONUlNSTZJVjRJRTcweR-0VgK3lur9gBtU5_DuIVJabSXtfkclZhDUoFuFDlfMD5-GDe326FtDhWlt6re-16Ki9NHR_tcKX77e4MN4pQ2mz02AYE5IGZao1F4NVh7CTOPfjWpAOGPoOn5Eo2yOexgfdzpEPPguBDW82wVs4BALDepXCG5B40kbIjCdhCBAoePpH1dXejIh1F-uQvPL7w9_rJi-EvbznNWtTHaurroomgrgK1Av1tv7pvOdTYnb8EMNmy7RmNXwYKJ3WvIIgAUlCP-3La0TyL7yNzaFgYIXyn_sAJE8IZi3Qo29DALadzaDjNfE6H0L74J4nJZ7dF3f8O7_ANMGbX1P13OAUqaUrauSXKXmJ8j4h5GxKv_t2sz9-Pl6hrZbOWfrb1LsMSKoVWA3vYIqS8CW38k2wWJ5vvS5IPlvSq-jbiZwKvLFibu2R1r_8Uj_o4LQm1Es8wC49vs2AzN_GRVAMLVeo1zltM_XCG25jnLUQ614e2um6gC7vxz7a0wcpjZMl9ognHR8xKeP2Mh0k-_UiYnf3gghr4lwjDApovvgADOK37EG7GtWx7fQDvC-hb0LLCMBrshJzn793C0IE-iaDl1iTmgpwAkCzpBgF0OU_bWm5w%3D%3D&Signature=pR7gvzUEOK9F4U0MBGxTFDwdfAI%3D" -O LAB3.zip
```

Unzip after downloading:

```bash
unzip LAB3.zip
```

This is a temporary signed download link whose encoded expiration time is **October 24, 2026, 16:54:26 (Beijing Time)**. Please refresh the signed link if it has expired.

## 2. Organize the Lab Directory

Rename the extracted folder containing `devide_dataset.py` and the dataset files to **`Rnn`** and place it under **`/home/ma-user/work/`** so that the final path is exactly:

```text
/home/ma-user/work/Rnn/
```

For historical reasons, data and cache paths in the script are hardcoded to `/home/ma-user/work/Rnn`. Keep the directory capitalization exact, and make sure `devide_dataset.py`, `aclImdb_v1.tar.gz`, and `glove.6B.zip` sit directly inside that directory without an extra nested folder.

## 3. Run the Lab

Configure the environment according to Lab 3 in the Day 1 Lab Guide, then choose either of the following methods to run the experiment.

### Option 1: Fill in the Blanks Manually

`devide_dataset.py` in the downloaded archive is an exercise template containing `your code here` placeholders. Complete those sections by following the lab guide, then run:

```bash
cd /home/ma-user/work/Rnn
python devide_dataset.py
```

### Option 2: Use the Completed Reference Script

The reference script [devide_dataset_example.py](devide_dataset_example.py) in this repository is already complete and ready to run. Copy it or upload it via JupyterLab into `/home/ma-user/work/Rnn/`, then execute it.

If this repository is cloned at `/home/ma-user/work/aiteaching-en`, run:

```bash
cp /home/ma-user/work/aiteaching-en/day1/lab3/devide_dataset_example.py /home/ma-user/work/Rnn/
cd /home/ma-user/work/Rnn
python devide_dataset_example.py
```

Adjust the source path in the `cp` command if you cloned the repository elsewhere. Because the example script uses a separate filename, it can coexist alongside the template `devide_dataset.py` in the same directory.
