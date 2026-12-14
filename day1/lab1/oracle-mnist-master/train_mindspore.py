import os
import gzip
from datetime import datetime
import numpy as np
import mindspore as ms
import mindspore.nn as nn
import mindspore.dataset.vision as vision
import mindspore.dataset.transforms as transforms
from mindspore.dataset import GeneratorDataset
from mindspore.context import set_context, GRAPH_MODE
from mindspore import Model, LossMonitor, TimeMonitor
from mindspore.train.callback import Callback

from tqdm import tqdm


def status(message):
    print(f"[Oracle-MNIST][{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


status("initializing MindSpore GRAPH_MODE on Ascend device 0")
set_context(mode=GRAPH_MODE, device_target="Ascend", device_id=0)
status("MindSpore context is ready")

class LeNet(nn.Cell):
    def __init__(self):
        super(LeNet, self).__init__()
        self.sequence = nn.SequentialCell(
            nn.Conv2d(1, 6, 5, 1, "pad", padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5, 1, "pad"),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            # nn.Dropout(0.5),
            nn.Dense(400, 120),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Dense(120, 84),
            nn.ReLU(),
            nn.Dropout(p=0.05),
            nn.Dense(84, 10),
            nn.LogSoftmax(1)
        )
    
    def construct(self, x):
        return self.sequence(x)


"""
    ImageList class is used to load image data and their corresponding labels.
"""
class ImageList:
    """
        path: The directory path where the image and label files are located.
        kind: The type of image and label files, used to construct the file names.
        transform: The transformation function for image preprocessing, default is None.
    """
    def __init__(self, path, kind, transform=None):
        super(ImageList, self).__init__()
        self.labels_path = os.path.join(path, "%s-labels-idx1-ubyte.gz" % kind)
        self.images_path = os.path.join(path, "%s-images-idx3-ubyte.gz" % kind)
        self.images = None
        self.labels = None
        self.transform = transform
        self.__load_data()


    """
        Load images and labels from gzip files into memory.
    """
    def __load_data(self):
        status(f"loading labels from {self.labels_path}")
        with gzip.open(self.labels_path, 'rb') as lbpath:
            self.labels = np.frombuffer(lbpath.read(), dtype=np.uint8, offset=8)
        status(f"labels loaded: {len(self.labels)} samples")
        status(f"loading images from {self.images_path}")
        with gzip.open(self.images_path, 'rb') as imgpath:
            self.images = np.frombuffer(imgpath.read(), dtype=np.uint8, offset=16).reshape(len(self.labels), 28, 28)
        status(f"images loaded: shape={self.images.shape}")
        print("Images and Labels Loaded Successfully.", flush=True)


    """
        Supports indexing operation, returns the image and label according to the index.
        index: The index of the image and label.
        image: The image corresponding to the index.
        label: The label corresponding to the index, converted to a MindSpore Tensor.
    """
    def __getitem__(self, index):
        image, label = self.images[index], int(self.labels[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, ms.Tensor(label, ms.int32)


    """
        Returns the number of images in the dataset.
    """
    def __len__(self):
        assert len(self.images) == len(self.labels) # Ensures that the number of images matches the number of labels.
        return len(self.images)


class ProgressMonitor(Callback):
    """Print training milestones without changing the training computation."""

    def __init__(self, print_every=50):
        super().__init__()
        self.print_every = print_every

    def on_train_epoch_begin(self, run_context):
        cb_params = run_context.original_args()
        epoch = getattr(cb_params, "cur_epoch_num", "?")
        status(f"epoch {epoch} started")

    def on_train_step_begin(self, run_context):
        cb_params = run_context.original_args()
        step = getattr(cb_params, "cur_step_num", 0)
        if step == 1 or step % self.print_every == 0:
            epoch = getattr(cb_params, "cur_epoch_num", "?")
            status(f"epoch {epoch}, global step {step}: step started (graph execution may compile here)")

    def on_train_step_end(self, run_context):
        cb_params = run_context.original_args()
        step = getattr(cb_params, "cur_step_num", 0)
        if step == 1 or step % self.print_every == 0:
            epoch = getattr(cb_params, "cur_epoch_num", "?")
            status(f"epoch {epoch}, global step {step}: step finished")

    def on_train_epoch_end(self, run_context):
        cb_params = run_context.original_args()
        epoch = getattr(cb_params, "cur_epoch_num", "?")
        status(f"epoch {epoch} finished; evaluation may follow")


if __name__ == "__main__":
    print("-----Oracle-MNIST-----", flush=True)

    epochs = 15
    batch_size = 64
    status(f"training configuration: epochs={epochs}, batch_size={batch_size}")
    #learning_rate = 0.5

    status("building LeNet network")
    network = LeNet()
    status("creating loss function")
    loss_fn = nn.CrossEntropyLoss()
    #optimizer = nn.Adam(network.trainable_params())
    optimizer = nn.SGD(network.trainable_params(), learning_rate=0.1, momentum=0.5)
    model = Model(network, loss_fn, optimizer, metrics={'accuracy'})
    status("network, loss, optimizer, and Model are ready")


    status("building image transforms")
    transform = transforms.Compose([
        # vision.Resize((32, 32)),  # Resize image to 32x32
        # vision.RandomHorizontalFlip(prob=0.5),  # 50% probability of horizontal flip
        # vision.RandomRotation(degrees=15),  # Randomly rotate image within ±15 degrees
        # vision.RandomResizedCrop((28, 28), scale=(0.8, 1.0)),  # Randomly crop and resize back to 28x28
        # vision.RandomColorAdjust(brightness=0.2, contrast=0.2),  # Randomly adjust brightness and contrast
        vision.ToTensor(),  # Convert image to tensor
        vision.Normalize(mean=(0.5, ), std=(0.5, ))  # Normalize
    ])

    """
        Create the instances of the training dataset and the test dataset.
        Use MindSpore's GeneratorDataset to create a training data loader, shuffle the data, and set the batch size
        Use MindSpore's GeneratorDataset to create a test data loader, do not shuffle the data, and set the batch size
    """
    status("loading training and test datasets")
    train_data = ImageList("./oracle", kind="train", transform=transform)
    test_data = ImageList("./oracle", kind="t10k", transform=transforms.Compose([vision.ToTensor(), vision.Normalize((0.5, ), (0.5, ))]))
    status("creating MindSpore data loaders")
    train_loader = GeneratorDataset(train_data, column_names=["image", "label"], shuffle=True).batch(batch_size, drop_remainder=True)
    test_loader = GeneratorDataset(test_data, column_names=["image", "label"], shuffle=False).batch(batch_size)
    status("data loaders are ready")


    loss_callback = LossMonitor()
    progress_callback = ProgressMonitor(print_every=50)
    # model.train(epochs, train_loader, callbacks=[time_callback, loss_callback, history_callback])
    # model.eval(test_loader, callbacks=[time_callback, loss_callback, history_callback])
    status("starting model.fit (non-sink mode: per-step loss/progress will be visible); first step still needs graph compilation")
    model.fit(epochs, train_loader, test_loader, callbacks=[TimeMonitor(), loss_callback, progress_callback], dataset_sink_mode=False)
    status("model.fit completed")
