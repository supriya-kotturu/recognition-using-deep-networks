import sys
import matplotlib.pyplot as plt
from recognition.data import load_datasets
from torchvision import datasets

def plot_first_six(test_set):
    plt.figure()
    for i in range(6):
        img, label = test_set[i]
        plt.subplot(2, 3, i + 1)
        plt.imshow(img[0], cmap="gray")
        plt.title(f"Label: {label}")
        plt.xticks([])
        plt.yticks([])
        
    plt.savefig("outputs/figures/task1a_first_six.png", dpi=150, bbox_inches="tight")
    plt.show()



def main(argv):
    train_set, test_set = load_datasets(dataset_cls=datasets.MNIST)
    img, label = test_set[0]
    print(len(train_set), len(test_set), img.shape, img.min().item(), img.max().item())
    plot_first_six(test_set)


if __name__ == "__main__":
    main(sys.argv)