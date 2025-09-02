import torch
import matplotlib.pyplot as plt
import os

# Load the saved predictions file
file_path = '/data/paditya/WF_Unet_Copy_V1/lightning_logs/predictions_0ytgupkf.pt'
fire_masks_combined = torch.load(file_path)
# Extract data
x_af = fire_masks_combined[0]  # Current fire
y_hat = fire_masks_combined[1]  # Predicted next day
y = fire_masks_combined[2]  # True next day
y_binary = (y_hat > 0.1).float()

def plot_and_save_preds(x_af, y, y_swin, num_data_points, output_dir="output_images"):
    
    # Create directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    fire_pixel_counts = torch.sum(y == 1, dim=(1, 2)).cpu().numpy()

    # Get the indices of the top num_data_points with the most fire pixels
    top_indices = fire_pixel_counts.argsort()[-num_data_points:][::-1]

    # Plot and save each of the selected data points as a separate figure
    for i, idx in enumerate(top_indices):
        # Create a new figure for each row
        fig, axs = plt.subplots(1, 2, figsize=(10, 2))

        # True next day (y)
        axs[0].imshow(y[idx].cpu().numpy(), cmap='viridis')
        axs[0].set_title('True Next Day')
        axs[0].axis('off')

        # Predicted next day by SwinUnet (y_swin)
        y_swin_binary = (torch.sigmoid(y_swin[idx]) > 0.1).float()
        axs[1].imshow(y_swin_binary.cpu().numpy(), cmap='viridis')
        axs[1].set_title('Predicted Next (Swin)')
        axs[1].axis('off')

        # Save the figure to disk
        plt.tight_layout()
        fig_path = os.path.join(output_dir, f"pred_plot_{i + 1}.png")
        plt.savefig(fig_path)
        plt.close(fig)  # Close the figure to free up memory

    print(f"Saved {num_data_points} figures to {output_dir}")

if __name__ == "__main__":
    plot_and_save_preds(x_af, y, y_hat, num_data_points=40)
