#!/bin/sh
set -eu
cd "$(dirname "$0")"
mkdir -p models
release=https://github.com/k2-fsa/sherpa-onnx/releases/download
if [ ! -f models/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx ]; then
    curl -fsSL "$release/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" -o models/segmentation.tar.bz2
    tar -xjf models/segmentation.tar.bz2 -C models
    rm models/segmentation.tar.bz2
fi
if [ ! -f models/speaker.onnx ]; then
    curl -fsSL "$release/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx" -o models/speaker.tmp
    mv models/speaker.tmp models/speaker.onnx
fi
