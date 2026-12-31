%% 1. ラベルファイル（oi300_labels.mat）の読み込み
labelData = load("matlab\oi300_labels.mat");
fieldNames = fieldnames(labelData);
rawLabels = labelData.(fieldNames{1});

classNames = string(rawLabels);
classNames = classNames(:); % 300x1 の string ベクトルに整える

%% 2. ONNX モデルの読み込み
onnxFile = "matlab\vgg16_gap_oi300.onnx";
net = importNetworkFromONNX(onnxFile, InputDataFormats="BCSS");

% 入力サイズ（[224 224 3]）
inputSize = [224 224];

% 学習時（ToTensor + Normalize）と同じ定数
meanRGB = reshape(single([0.485, 0.456, 0.406]), [1 1 3]);
stdRGB  = reshape(single([0.229, 0.224, 0.225]), [1 1 3]);

%% 3. USB カメラの接続
cam = webcam('Microsoft® LifeCam Studio(TM)');
cam.Resolution = '640x360';
hFig = figure('Name', 'VGG16_GAP (Open Images V7 300-class Scratch)');
hImg = imshow(zeros(360, 640, 3, 'uint8'));
hTitle = title('Initializing...', 'FontSize', 13, 'FontWeight', 'bold', 'Color', [0.4 0.9 1.0]);

%% 4. リアルタイム推論ループ
while ishandle(hFig)
    img = snapshot(cam);
    imgResized = imresize(img, inputSize);

    % 学習時と同じ正規化: (img/255 - mean) / std
    inputData = (single(imgResized) / 255.0 - meanRGB) ./ stdRGB;

    % SSCB（H x W x C x B）として推論
    dlIn = dlarray(inputData, 'SSCB');
    dlOut = predict(net, dlIn);
    scores = double(extractdata(dlOut));
    scores = scores(:);

    % Softmax で確率に変換
    expScores = exp(scores - max(scores));
    probs = expScores / sum(expScores);

    % Top-3 をタイトルに表示
    [sortedProbs, sortedIdx] = sort(probs, 'descend');
    k = min(3, numel(sortedIdx));
    parts = strings(1, k);
    for i = 1:k
        idx = sortedIdx(i);
        if numel(classNames) >= idx
            parts(i) = sprintf('%s (%.1f%%)', classNames(idx), sortedProbs(i) * 100);
        else
            parts(i) = sprintf('Class %d (%.1f%%)', idx, sortedProbs(i) * 100);
        end
    end

    set(hImg, 'CData', img);
    set(hTitle, 'String', strjoin(parts, '  |  '));
    drawnow limitrate;
end

%% 5. 終了処理
clear cam;
