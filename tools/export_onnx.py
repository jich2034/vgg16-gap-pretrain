import scipy.io as sio
import torch
from torchvision.models import VGG16_BN_Weights
from train import LitVGG16_GAP  # ← メインの学習ファイルからインポート

# 1. モデルのロードと推論モード化
ckpt_path = "checkpoints_gap/vgg16-imagenet-epoch=277-val_loss=1.519.ckpt" # またはベストモデルのパス
lit_model = LitVGG16_GAP.load_from_checkpoint(ckpt_path, num_classes=1000)
model = lit_model.model.eval().to("cpu")

# 2. ONNX 形式でエクスポート
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy_input,
    "vgg16_gap.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
)

# 3. 1000クラス名も一緒に .mat で書き出しておくと MATLAB 側がさらに便利
categories = VGG16_BN_Weights.DEFAULT.meta["categories"]
sio.savemat("imagenet_labels.mat", {"labels": categories})

print("✅ vgg16_gap.onnx と imagenet_labels.mat の出力完了！")
