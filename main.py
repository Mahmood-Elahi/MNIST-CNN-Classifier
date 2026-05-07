import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split

from model import MNIST_CNN
from train import train_one_epoch
from evaluate import evaluate
from visualize import (
    show_sample_images,
    plot_loss_curve,
    plot_accuracy_curve,
    show_test_predictions
)


def main():
    # Use GPU if available, otherwise use CPU.
    #
    # For this MNIST project, CPU is enough because the images are small.
    # MNIST images are only 28x28 pixels.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create the outputs folder if it does not already exist.
    #
    # This folder stores:
    # - sample images
    # - loss curve
    # - accuracy curve
    # - test prediction examples
    # - saved model weights
    os.makedirs("outputs", exist_ok=True)

    # Define preprocessing for every MNIST image.
    #
    # transforms.ToTensor():
    # Converts each image into a PyTorch tensor.
    #
    # Original image shape:
    # [28, 28]
    #
    # After ToTensor:
    # [1, 28, 28]
    #
    # 1 = grayscale channel
    #
    # transforms.Normalize((0.1307,), (0.3081,)):
    # Normalizes MNIST using its known mean and standard deviation.
    # This helps training remain stable.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Load the official MNIST training dataset.
    #
    # This contains 60,000 labeled images.
    #
    # These 60,000 images will be split into:
    # 50,000 training images
    # 10,000 validation images
    full_train_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    # Load the official MNIST test dataset.
    #
    # This contains 10,000 labeled images.
    #
    # The test dataset is kept separate and only used after training
    # and validation are complete.
    test_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    # Define the split sizes.
    #
    # Training set:
    # Used to update model weights.
    #
    # Validation set:
    # Used to check model performance during training.
    # It does not update model weights.
    #
    # Test set:
    # Used only at the end for final evaluation.
    train_size = 50000
    val_size = 10000

    # Split the official MNIST training set into training and validation sets.
    #
    # generator=torch.Generator().manual_seed(42):
    # Makes the split reproducible.
    #
    # This means the same images will go into the training and validation
    # sets every time the code is run.
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # batch_size=64:
    # The model processes 64 images at a time.
    #
    # Larger batch size:
    # Can be faster but uses more memory.
    #
    # Smaller batch size:
    # Uses less memory but may train more slowly.
    batch_size = 64

    # DataLoader feeds the training dataset into the model in batches.
    #
    # shuffle=True:
    # Randomizes the training image order each epoch.
    # This helps prevent the model from learning based on a fixed image order.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    # Validation DataLoader.
    #
    # shuffle=False:
    # No need to shuffle because validation only measures performance.
    # The model does not learn from the validation set.
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    # Test DataLoader.
    #
    # shuffle=False:
    # The test set is only used for final evaluation after training.
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    # Save example training images to confirm the dataset loaded correctly.
    #
    # This creates:
    # outputs/sample_mnist_images.png
    show_sample_images(
        train_loader,
        save_path="outputs/sample_mnist_images.png"
    )

    # Create the CNN model and move it to the selected device.
    #
    # If CUDA is available:
    # model goes to GPU.
    #
    # Otherwise:
    # model stays on CPU.
    model = MNIST_CNN().to(device)

    # Print the model architecture in the terminal.
    print(model)

    # CrossEntropyLoss is used because the model outputs 10 class scores
    # and each label is one correct class.
    #
    # outputs shape:
    # [batch_size, 10]
    #
    # labels shape:
    # [batch_size]
    #
    # CrossEntropyLoss compares the class scores against the correct labels.
    criterion = nn.CrossEntropyLoss()

    # Adam updates the model weights during training.
    #
    # lr=0.001:
    # The learning rate controls how large each weight update is.
    #
    # If lr is too high:
    # Training may become unstable.
    #
    # If lr is too low:
    # Training may be very slow.
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    
    # It will probably stop earlier because early stopping is enabled.
    #
    num_epochs = 15

    # Store loss and accuracy values so they can be plotted after training.
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    # ------------------------------------------------------------
    # Best Model Tracking + Early Stopping
    # ------------------------------------------------------------
    # We track validation loss because it is usually the better signal
    # for detecting whether the model is improving or starting to overfit.
    #
    # Lower validation loss = better.
    #
    # We also track validation accuracy because it is easier to understand.
    # Higher validation accuracy = better.
    # ------------------------------------------------------------

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_model_weights = None

    # patience controls how long the model is allowed to continue training
    # without improving validation loss.
    #
    # patience=3 means:
    # stop if validation loss does not improve for 3 epochs in a row.
    patience = 3
    patience_counter = 0

    # min_loss_improvement avoids treating tiny random changes as meaningful.
    #
    # Example:
    # 0.04001 -> 0.04000 is technically lower, but not meaningfully better.
    #
    # With min_loss_improvement=0.001:
    # validation loss must improve by at least 0.001 to reset patience.
    min_loss_improvement = 0.001

    # Training and validation loop.
    #
    # Each epoch does two things:
    # 1. Train on training data and update weights.
    # 2. Evaluate on validation data without updating weights.
    #
    # The test dataset is not used inside this loop.
    for epoch in range(num_epochs):
        # Train on the training set.
        #
        # This updates the model weights using:
        # - forward pass
        # - loss calculation
        # - backpropagation
        # - optimizer step
        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device
        )

        # Evaluate on the validation set.
        #
        # This checks performance during training but does not update weights.
        val_loss, val_acc = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device
        )

        # Save values for the visual graphs.
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        # ------------------------------------------------------------
        # Check whether validation loss improved.
        # ------------------------------------------------------------
        # If validation loss improves, save this model as the best model.
        #
        # This means the model is selected based on validation performance,
        # not training performance and not test performance.
        # ------------------------------------------------------------

        val_loss_improved = val_loss < best_val_loss - min_loss_improvement

        if val_loss_improved:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1

            # deepcopy saves a separate copy of the model's current weights.
            # Without deepcopy, the weights could keep changing as training continues.
            best_model_weights = copy.deepcopy(model.state_dict())

            # Reset patience because validation loss improved.
            patience_counter = 0

            improvement_status = "Validation loss improved"
        else:
            # Increase patience counter because validation loss did not improve.
            patience_counter += 1
            improvement_status = "No validation loss improvement"

        # ------------------------------------------------------------
        # Track train-validation accuracy gap.
        # ------------------------------------------------------------
        # A large gap can suggest memorization.
        #
        # For this MNIST project:
        # gap under 3% is usually acceptable.
        #
        # Example overfitting pattern:
        # Train Acc: 99.90%
        # Val Acc: 95.00%
        # Gap: 4.90%
        # ------------------------------------------------------------

        accuracy_gap = train_acc - val_acc

        if accuracy_gap >= 3.0:
            generalization_status = "Possible overfitting"
        else:
            generalization_status = "Generalizing well"

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f}, "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.2f}% | "
            f"Best Val Loss: {best_val_loss:.4f} "
            f"(Epoch {best_epoch}) | "
            f"Best Val Acc: {best_val_acc:.2f}% | "
            f"{improvement_status} | "
            f"Patience: {patience_counter}/{patience} | "
            f"Gap: {accuracy_gap:.2f}% | "
            f"{generalization_status}"
        )

        # ------------------------------------------------------------
        # Early stopping.
        # ------------------------------------------------------------
        # If validation loss has not improved for several epochs,
        # stop training early.
        #
        # This prevents the model from continuing to memorize the training set
        # after validation performance has stopped improving.
        # ------------------------------------------------------------

        if patience_counter >= patience:
            print(
                f"\nEarly stopping triggered at epoch {epoch + 1}. "
                f"Best model was from epoch {best_epoch}."
            )
            break

    # Save the training and validation loss curve.
    #
    # This creates:
    # outputs/loss_curve.png
    plot_loss_curve(
        train_losses,
        val_losses,
        save_path="outputs/loss_curve.png"
    )

    # Save the training and validation accuracy curve.
    #
    # This creates:
    # outputs/accuracy_curve.png
    plot_accuracy_curve(
        train_accuracies,
        val_accuracies,
        save_path="outputs/accuracy_curve.png"
    )

    # ------------------------------------------------------------
    # Load the best model before testing.
    # ------------------------------------------------------------
    # The best model is selected using validation loss.
    #
    # The test set is still untouched until the final evaluation.
    #
    # This is better than testing the final epoch because the final epoch
    # may not be the best generalizing model.
    # ------------------------------------------------------------

    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)

    # Save the best validation-loss model.
    #
    # This creates:
    # outputs/best_mnist_cnn_model.pth
    torch.save(model.state_dict(), "outputs/best_mnist_cnn_model.pth")

    print("\nTraining Summary")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print(f"Best Validation Accuracy at Best Loss: {best_val_acc:.2f}%")
    print(f"Best Epoch: {best_epoch}")
    print(f"Epochs Run: {len(train_losses)}")

    # ------------------------------------------------------------
    # Final test evaluation.
    # ------------------------------------------------------------
    # The test dataset is only used here after:
    # 1. Training is complete.
    # 2. The best model has been selected using validation loss.
    #
    # This gives a fair estimate of how well the selected model performs
    # on unseen images.
    # ------------------------------------------------------------

    test_loss, test_acc = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device
    )

    print(f"\nFinal Test Loss: {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_acc:.2f}%")

    # Save example predictions from the test set.
    #
    # This creates:
    # outputs/test_predictions.png
    #
    # The image shows:
    # - the true label
    # - the model's predicted label
    show_test_predictions(
        model=model,
        dataloader=test_loader,
        device=device,
        save_path="outputs/test_predictions.png"
    )

    # Save the selected model weights.
    #
    # This creates:
    # outputs/mnist_cnn_model.pth
    #
    # This is the same best validation-loss model loaded before testing.
    torch.save(model.state_dict(), "outputs/mnist_cnn_model.pth")

    print("Best model saved to outputs/best_mnist_cnn_model.pth")
    print("Selected model saved to outputs/mnist_cnn_model.pth")


if __name__ == "__main__":
    main()