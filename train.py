import torch


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    # Enables training mode.
    # This is used during the part of the pipeline where model weights update.
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    # dataloader gives batches of:
    # images -> input data
    # labels -> correct answers
    #
    # Example image batch shape:
    # [64, 1, 28, 28]
    #
    # 64 = batch size
    # 1 = grayscale channel
    # 28 = height
    # 28 = width
    for images, labels in dataloader:
        # Move the current batch to the selected device.
        # In this project, this will most likely be CPU.
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass.
        # The model takes a batch of images and outputs class scores.
        #
        # Input shape:
        # [64, 1, 28, 28]
        #
        # Output shape:
        # [64, 10]
        #
        # 64 = number of images in the batch
        # 10 = one score for each digit class from 0 to 9
        outputs = model(images)

        # Compare the model's output scores with the correct labels.
        #
        # outputs shape:
        # [64, 10]
        #
        # labels shape:
        # [64]
        #
        # Each label is the correct digit for one image.
        #
        # CrossEntropyLoss expects raw class scores, so we do not manually
        # apply softmax before passing outputs into the loss function.
        loss = criterion(outputs, labels)

        # Clear gradients from the previous batch.
        # PyTorch accumulates gradients by default, so this must be done
        # before calculating new gradients.
        optimizer.zero_grad()

        # Calculate gradients for the current batch.
        # These gradients show how much each weight contributed to the loss.
        loss.backward()

        # Update model weights using the calculated gradients.
        # This is the step where the model actually learns from the batch.
        optimizer.step()

        # Store the current batch loss.
        # loss.item() converts the tensor loss into a normal Python number.
        running_loss += loss.item()

        # Convert output scores into predicted classes.
        #
        # torch.max(outputs, 1) checks across the class dimension.
        #
        # outputs shape:
        # [64, 10]
        #
        # Dimension 1 contains the 10 class scores.
        #
        # predicted shape:
        # [64]
        #
        # Each value is the predicted digit class for one image.
        _, predicted = torch.max(outputs, 1)

        # Count how many images were processed.
        total += labels.size(0)

        # Count how many predictions matched the correct labels.
        correct += (predicted == labels).sum().item()

    # Average loss across all batches in this epoch.
    epoch_loss = running_loss / len(dataloader)

    # Accuracy across the full training dataset for this epoch.
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy