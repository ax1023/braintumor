import torch 
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score
import numpy as np

class Evaluator:
    def __init__(self, model, test_loader, device):
        self.model = model
        self.dataloader = test_loader
        self.device = device

    def evaluate(self):
        all_preds = []
        all_masks = []

        with torch.no_grad():
            for images, masks in self.dataloader:
                images, masks = images.to(self.device), masks.to(self.device)

                outputs = torch.sigmoid(self.model(images))
                preds = (outputs > 0.5).float()

                all_preds.append(preds.view(preds.size(0), -1).cpu().numpy())
                all_masks.append(masks.view(masks.size(0), -1).cpu().numpy())

        all_preds = np.concatenate(all_preds, axis=0).flatten()
        all_targets = np.concatenate(all_masks, axis=0).flatten()

        f1 = f1_score(all_targets, all_preds)
        jaccard = jaccard_score(all_targets, all_preds)
        precision = precision_score(all_targets, all_preds)
        recall = recall_score(all_targets, all_preds)

        print(f"\nTest Set Evaluation:")
        print(f"F1 Score:      {f1:.4f}")
        print(f"IoU:           {jaccard:.4f}")
        print(f"Precision:     {precision:.4f}")
        print(f"Recall:        {recall:.4f}")

        return {
            "F1 Score": f1,
            "Jaccard Index": jaccard,
            "Precision": precision,
            "Recall": recall
        }