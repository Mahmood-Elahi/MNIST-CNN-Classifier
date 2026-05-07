import torch


def evaluate(model, dataloader, criterion, device):
    # Enables evaluation mode.
    # This is used for validation and testing because weights should not update.
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    # torch.no_grad() disables gradient tracking.
    #
    # During validation and testing:
    # - We only measure performance.
    # - We do not update weights.
    #
    # This saves memory and makes evaluation faster.
    with torch.no_grad():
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
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass only.
            #
            # No loss.backward()
            # No optimizer.step()
            #
            # This means the model is being evaluated, not trained.
            outputs = model(images)

            # Calculate loss for reporting validation/test performance.
            #
            # This does not update the model.
            # It only measures how far the predictions are from the labels.
            loss = criterion(outputs, labels)

            running_loss += loss.item()

            # Convert output scores into predicted classes.
            #
            # Output shape:
            # [batch_size, 10]
            #
            # Predicted shape:
            # [batch_size]
            #
            # The predicted class is the index with the highest score.
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    # Average loss across all validation/test batches.
    epoch_loss = running_loss / len(dataloader)

    # Accuracy across the full validation/test dataset.
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy