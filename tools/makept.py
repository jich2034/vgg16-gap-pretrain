import torch
# VGG16_GAP だけはモデルの器として必要（同じファイルに書くか import する）
from src.train import VGG16_GAP  

ckpt = torch.load("checkpoints_gap/vgg16-imagenet-epoch=277-val_loss=1.519.ckpt", map_location="cpu", weights_only=False)
raw_state_dict = ckpt["state_dict"]

# キー名の先頭の "model." を取り除いて純粋な VGG16_GAP 用にする
clean_state_dict = {
    k.replace("model.", "", 1): v
    for k, v in raw_state_dict.items()
    if k.startswith("model.")
}

model = VGG16_GAP(num_classes=1000)
model.load_state_dict(clean_state_dict, strict=True)
model.eval()

# .pth と .pt の両方を出力
torch.save(model.state_dict(), "vgg16_gap_weights.pth")
torch.jit.trace(model, torch.randn(1, 3, 224, 224)).save("vgg16_gap_traced.pt")
print("✅ 変換完了！")
