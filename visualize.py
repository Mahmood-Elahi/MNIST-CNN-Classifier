import torch
import matplotlib.pyplot as plt


def show_sample_images(dataloader, save_path):
    # Take one batch from the dataloader to preview the dataset.
    #
    # images shape:
    # [64, 1, 28, 28]
    #
    # labels shape:
    # [64]
    #
    # This visualization confirms that the dataset loaded correctly.
    images, labels = next(iter(dataloader))

    plt.figure(figsize=(10, 4))

    for i in range(10):
        # Each MNIST image has shape:
        # [1, 28, 28]
        #
        # 1 = grayscale channel
        # 28 = height
        # 28 = width
        #
        # squeeze() removes the grayscale channel dimension:
        # [1, 28, 28] -> [28, 28]
        #
        # matplotlib expects a 2D image for grayscale display.
        image = images[i].squeeze()

        # Convert label tensor into a normal Python number.
        label = labels[i].item()

        # Create a 2-row, 5-column image grid.
        plt.subplot(2, 5, i + 1)

        # cmap="gray" displays the image as grayscale instead of color.
        plt.imshow(image, cmap="gray")

        plt.title(f"Label: {label}")
        plt.axis("off")

    plt.tight_layout()

    # Save the plot into the outputs folder instead of only showing it.
    # This is useful for GitHub because the image can be included in the README.
    plt.savefig(save_path)

    # Close the plot to prevent extra memory usage.
    plt.close()


def plot_loss_curve(train_losses, val_losses, save_path):
    # Plot training and validation loss to check learning behavior.
    #
    # Good pattern:
    # Training loss decreases.
    # Validation loss also decreases or stays low.
    #
    # Possible overfitting pattern:
    # Training loss keeps decreasing while validation loss starts increasing.
    plt.figure(figsize=(8, 5))

    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")

    plt.legend()
    plt.grid(True)

    # Save the curve for the project outputs.
    plt.savefig(save_path)

    plt.close()


def plot_accuracy_curve(train_accuracies, val_accuracies, save_path):
    # Plot training and validation accuracy to compare learning progress
    # against generalization performance.
    #
    # Good pattern:
    # Training accuracy increases.
    # Validation accuracy also increases or remains close to training accuracy.
    #
    # Possible overfitting pattern:
    # Training accuracy becomes very high while validation accuracy stops improving.
    plt.figure(figsize=(8, 5))

    plt.plot(train_accuracies, label="Training Accuracy")
    plt.plot(val_accuracies, label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training vs Validation Accuracy")

    plt.legend()
    plt.grid(True)

    # Save the curve for the project outputs.
    plt.savefig(save_path)

    plt.close()


def show_test_predictions(model, dataloader, device, save_path, num_images=10):
    # Use evaluation mode because this function only visualizes predictions.
    # The model should not update weights while making test predictions.
    model.eval()

    # Take one batch from the test dataset.
    #
    # images shape:
    # [64, 1, 28, 28]
    #
    # labels shape:
    # [64]
    images, labels = next(iter(dataloader))

    images = images.to(device)
    labels = labels.to(device)

    # Predict without calculating gradients.
    # This is used because we only need the final output scores.
    with torch.no_grad():
        # outputs shape:
        # [64, 10]
        #
        # 64 = batch size
        # 10 = class scores for digits 0 to 9
        outputs = model(images)

        # predictions shape:
        # [64]
        #
        # Each prediction is the digit class with the highest output score.
        _, predictions = torch.max(outputs, 1)

    # Move tensors back to CPU so matplotlib can display them.
    images = images.cpu()
    labels = labels.cpu()
    predictions = predictions.cpu()

    plt.figure(figsize=(10, 4))

    for i in range(num_images):
        # Convert image from:
        # [1, 28, 28] -> [28, 28]
        image = images[i].squeeze()

        true_label = labels[i].item()
        predicted_label = predictions[i].item()

        plt.subplot(2, 5, i + 1)
        plt.imshow(image, cmap="gray")

        # Shows both the real label and the model's prediction.
        # This makes it easy to visually inspect whether the model is correct.
        plt.title(f"True: {true_label}\nPred: {predicted_label}")

        plt.axis("off")

    plt.tight_layout()

    # Save prediction examples for the GitHub project.
    plt.savefig(save_path)

    plt.close()