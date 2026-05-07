import torch.nn as nn


class MNIST_CNN(nn.Module):
    def __init__(self):
        super(MNIST_CNN, self).__init__()

        self.conv_block = nn.Sequential(
            # First convolution layer.
            #
            # Input shape:
            # [batch_size, 1, 28, 28]
            #
            # batch_size = number of images processed at once
            # 1 = grayscale channel
            # 28 = image height
            # 28 = image width
            #
            # in_channels=1:
            # MNIST images are grayscale, so each image has 1 input channel.
            #
            # out_channels=32:
            # The layer learns 32 filters, producing 32 feature maps.
            #
            # kernel_size=3:
            # The filter is 3x3 pixels.
            # A 3x3 kernel looks at a small local region of the image.
            #
            # padding=1:
            # Adds 1 pixel of padding around the image border.
            # This helps preserve the spatial size after convolution.
            #
            # Without padding:
            # 28x28 would shrink to 26x26 when using a 3x3 kernel.
            #
            # With padding=1:
            # 28x28 stays 28x28.
            #
            # Output shape:
            # [batch_size, 32, 28, 28]
            nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            # ReLU keeps positive values and turns negative values into 0.
            # This helps the model learn non-linear patterns instead of only
            # simple straight-line relationships.
            nn.ReLU(),

            # Max pooling reduces the spatial size of the feature maps.
            #
            # Input shape:
            # [batch_size, 32, 28, 28]
            #
            # kernel_size=2:
            # Looks at a 2x2 region.
            #
            # stride=2:
            # Moves 2 pixels at a time.
            #
            # This reduces:
            # 28x28 -> 14x14
            #
            # The number of feature maps stays the same:
            # [batch_size, 32, 28, 28] -> [batch_size, 32, 14, 14]
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Second convolution layer.
            #
            # Input shape:
            # [batch_size, 32, 14, 14]
            #
            # in_channels=32:
            # This layer receives the 32 feature maps created by the first
            # convolution layer.
            #
            # out_channels=64:
            # This layer learns 64 deeper feature maps.
            #
            # kernel_size=3 and padding=1:
            # Keeps the 14x14 spatial size unchanged before pooling.
            #
            # Output shape:
            # [batch_size, 64, 14, 14]
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # Second max pooling layer.
            #
            # Input shape:
            # [batch_size, 64, 14, 14]
            #
            # kernel_size=2 and stride=2 reduce:
            # 14x14 -> 7x7
            #
            # Output shape:
            # [batch_size, 64, 7, 7]
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            # Flatten converts the CNN feature maps into a vector.
            #
            # Before flattening:
            # [batch_size, 64, 7, 7]
            #
            # After flattening:
            # [batch_size, 3136]
            #
            # 64 * 7 * 7 = 3136
            #
            # This is needed because Linear layers expect vector inputs,
            # not 2D feature maps.
            nn.Flatten(),

            # First fully connected layer.
            #
            # Input shape:
            # [batch_size, 3136]
            #
            # Output shape:
            # [batch_size, 128]
            #
            # This layer takes the extracted CNN features and maps them into
            # 128 learned values before final classification.
            nn.Linear(64 * 7 * 7, 128),

            nn.ReLU(),

            # Final classification layer.
            #
            # Input shape:
            # [batch_size, 128]
            #
            # Output shape:
            # [batch_size, 10]
            #
            # 10 = one score for each digit class:
            # 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
            #
            # The model does not output the final digit directly.
            # It outputs 10 scores, and the highest score becomes the prediction.
            nn.Linear(128, 10)
        )

    def forward(self, x):
        # First, the image passes through the convolution block to extract features.
        output_1 = self.conv_block(x)

        # Then, the extracted features pass through the classifier.
        final_output = self.classifier(output_1)

        return final_output