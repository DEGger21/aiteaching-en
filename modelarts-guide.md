# ModelArts NPU Rental Guide

This guide follows the English Huawei Cloud console used in the live demonstration. The instructor uses an account with access to the course resources. If you have access, you can follow along in your own console. Otherwise, follow the shared screen and use the [English lab materials](README.md). You do not need to create an instance to watch the demonstration.

## Step Overview

| Step | Where to look | What to do |
| :---: | --- | --- |
| 1 | Huawei Cloud search | Open **Console** under **ModelArts**. |
| 2 | Region and navigation | Select **CN Southwest-Guiyang1** and open **Notebook** under **Model Build**. |
| 3 | Notebook list | Reuse a suitable instance or click **Create**. |
| 4 | Auto Stop and Resource | Select **1 hour** and **Public resource pool**. |
| 5 | Select Resource Flavor | Choose one Ascend 910B NPU. |
| 6 | Environment | Choose the MindSpore 2.4.0 preset image. |
| 7 | WebIDE and Storage Settings | Enable both browser tools and configure the EVS data disk. |
| 8 | Access Configuration | Leave **Remote SSH** off for the browser demo. |
| 9 | Access Method | Open **Code Server Access** and verify the device. |

## 1. Access Huawei Cloud

Sign in with your training account. Enter `model` in the search bar. Find **ModelArts** in the results and click **Console** directly below it. Several services have a button with the same name.

<p align="center">
  <img src="assets/modelarts/p1.png" alt="Search results for model with the ModelArts row outlined in red" width="820" />
</p>

## 2. Select Region

In the top bar, use the location menu to select **CN Southwest-Guiyang1**, the region used in this demonstration. In the left menu, expand **Model Build** and select **Notebook**.

<p align="center">
  <img src="assets/modelarts/p2.png" alt="CN Southwest-Guiyang1 in the top bar and Notebook under Model Build in the left menu" width="900" />
</p>

## 3. Create Notebook

Check **Mine** for an existing course Notebook. If you already have a suitable running instance, go to [Step 9](#9-connect-to-the-environment). To create a new instance, click **Create** in the upper right. This opens the configuration form.

<p align="center">
  <img src="assets/modelarts/p3.png" alt="Notebook list with Create highlighted in the upper right" width="1000" />
</p>

## 4. Configure Hardware Resources

1. Keep the suggested **Name** or enter your own. Make a note of it so you can identify the instance later.
2. Enable **Auto Stop**. Under **Set Duration Time**, choose **1 hour** for the demo. The timer starts when the Notebook runs. Check the remaining time before a longer training run.
3. Under **Resource Pool Type**, select **Public resource pool**.
4. Click the pencil beside **Instance Specifications**. The example still shows a CPU here. You will select the NPU in the next step.

<p align="center">
  <img src="assets/modelarts/p4.png" alt="Auto Stop set to one hour, Public resource pool selected and the edit icon next to Instance Specifications" width="850" />
</p>

## 5. Select NPU

In **Select Resource Flavor**, open the **NPU** tab. Select the row with `1 * ascend-snt9b1` in the **NPUs** column, **24 vCPUs** and **192 GiB** of memory. Click **OK**.

If this row is missing, check the region and resource pool before selecting a different configuration. Check the current **Reference Price** in your console.

<p align="center">
  <img src="assets/modelarts/p5.png" alt="NPU tab with the single ascend-snt9b1 row selected and the OK button below" width="1000" />
</p>

## 6. Environment Image

Under **Environment**, choose **Preset Images** and click the pencil in the image field. In the **Image** panel, select **MindSpore**. Choose the following version and click **OK**.

```text
2.4.0-cann8.0.rc3-py3.9-euler2.10.10-aarch64-snt9b
```

Check the first three numbers carefully. The selected row starts with **2.4.0** and uses Python 3.9. The row immediately above it starts with **2.4.10** and uses Python 3.10.

<p align="center">
  <img src="assets/modelarts/p6.png" alt="MindSpore selected in the Image panel with the 2.4.0 image highlighted in the right column" width="1000" />
</p>

## 7. Disk Configuration and Code Server Setup

Under **WebIDE**, select **JupyterLab** and **Code Server**. The instructor uses Code Server. The JupyterLab terminal in the Lab 1 instructions connects to the same Notebook.

Under **Storage Settings**, leave the system disk unchanged and check these data disk fields.

| Field | Course setting |
| --- | --- |
| Data Disk Type | Elastic Volume Service (EVS) |
| Disk Size (GiB) | At least 100 |
| Mount Path | `/home/ma-user/work` (Working Directory) |

Save code, data and checkpoints in the mounted directory. The console warns that files outside persistent storage are deleted when the instance stops. EVS storage charges continue while the instance is stopped.

<p align="center">
  <img src="assets/modelarts/p7.png" alt="Both WebIDE tools selected, a 100 GiB EVS disk mounted at /home/ma-user/work and the optional Remote SSH setting" width="950" />
</p>

## 8. SSH (Optional)

**For browser access**, leave **Remote SSH** off. The screenshots in Steps 7 and 8 show it enabled to illustrate the optional local connection. Neither JupyterLab nor Code Server in the browser requires a key pair.

**For a local IDE**, enable **Remote SSH** under **Access Configuration**. Select an existing **Key Pair** or click **Create Key Pair**. Keep the private key on your own machine.

<p align="center">
  <img src="assets/modelarts/p8.png" alt="Optional Remote SSH with a Key Pair dropdown and Create Key Pair button" width="880" />
</p>

Before submitting a new request, check the NPU count, image, data disk, timer and estimated charges against your training account’s budget. Submit once, then return to the Notebook list.

## 9. Connect to the Environment

1. Locate your instance by name and wait for **Running** in the **Status** column.
2. Under **Operation**, click **Access Environment**.
3. In **Access Method**, select **WebIDE**. Click **Access** beside **Code Server Access**. The upper button opens JupyterLab instead.

<p align="center">
  <img src="assets/modelarts/p9.png" alt="Running Notebook with Access Environment highlighted and the lower Access button beside Code Server Access" width="980" />
</p>

In the Notebook terminal, run the following commands one line at a time.

```bash
cd /home/ma-user/work
pwd
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
```

Check that `pwd` prints `/home/ma-user/work` and that `npu-smi info` lists an Ascend device. If you have not already cloned the English lab repository, run this command from the working directory.

```bash
git clone https://github.com/DEGger21/aiteaching-en.git
```

Continue with [Day 1, Lab 1](day1/lab1/README.md).

## Important Notes

- **Continuing with Lab 1.** Keep the terminal open and check the time left before Auto Stop.
- **Finished for now.** Save your files under `/home/ma-user/work`, select **Stop** for your instance and wait for **Stopped**. Closing the browser tab can leave the instance running.
- **Before deleting an instance.** Back up any files you need. The console shows that EVS charges continue until the Notebook instance is deleted. Check with the organizer before deleting shared resources.
- **Using AI Assistants**: There is no need to install AI CLI tools directly on the server—see [README "Using AI Assistants with Huawei Cloud"](README.md#using-ai-assistants-with-huawei-cloud) for connecting from your local machine via SSH.
