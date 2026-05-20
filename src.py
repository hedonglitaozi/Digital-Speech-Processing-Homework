from flask import Flask, request, jsonify, send_file
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.signal import stft, istft
import os
import io
import base64
from PIL import Image

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

app = Flask(__name__)

# 自动创建静态文件夹
BASE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(BASE, 'static')
UPLOAD = os.path.join(BASE, 'uploads')
SPECS = os.path.join(STATIC, 'specs')
OUTPUTS = os.path.join(STATIC, 'outputs')

os.makedirs(UPLOAD, exist_ok=True)
os.makedirs(SPECS, exist_ok=True)
os.makedirs(OUTPUTS, exist_ok=True)


# -------------------------- 核心算法 --------------------------
def load_audio(file_path):
    data, sr = sf.read(file_path)
    if len(data.shape) > 1:
        data = data.mean(axis=1)
    return data, sr

def shift_pitch(audio, n_steps):
    scale = 2 ** (n_steps / 12)
    N = len(audio)
    x = np.arange(N)
    new_x = np.arange(0, N, scale)
    return np.interp(new_x, x, audio)

def shift_formant(audio, sr, factor):
    n_fft = 512
    hop_length = 128
    f, t, Zxx = stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft-hop_length)
    num_bins = Zxx.shape[0]
    new_Z = np.zeros_like(Zxx)
    for i in range(Zxx.shape[1]):
        idx = np.arange(num_bins)
        new_idx = idx / factor
        new_idx = np.clip(new_idx, 0, num_bins-1)
        new_Z[:,i] = np.interp(idx, new_idx, Zxx[:,i])
    _, out = istft(new_Z, fs=sr, nperseg=n_fft, noverlap=n_fft-hop_length)
    return out

def convert_all(audio, sr):
    results = {}
    a = shift_pitch(audio, 8)
    results["小孩"] = shift_formant(a, sr, 0.8)
    a = shift_pitch(audio, 5)
    results["少女"] = shift_formant(a, sr, 0.85)
    a = shift_pitch(audio, 2)
    results["少男"] = shift_formant(a, sr, 0.9)
    a = shift_pitch(audio, -3)
    results["大叔"] = shift_formant(a, sr, 1.1)
    return results

def gen_spectrogram(signal, sr, save_path):
    plt.figure(figsize=(5, 3))
    n_fft = 512
    hop = 128
    f, t, Z = stft(signal, fs=sr, nperseg=n_fft, noverlap=n_fft-hop)
    mag = np.abs(Z)
    mag_db = 20 * np.log10(mag + 1e-10)
    plt.pcolormesh(t, f, mag_db, shading='gouraud', cmap='jet')
    plt.colorbar(label='dB')
    plt.title("语谱图")
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=100)
    plt.close()

# -------------------------- 网页服务 --------------------------
@app.route('/')
def index():
    return '''
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>语音风格迁移变声器</title>
    <style>
        *{box-sizing:border-box}
        body{font-family:Microsoft YaHei;padding:30px;background:#f7f8fa}
        .box{max-width:1000px;margin:0 auto}
        .drop{border:3px dashed #409eff;padding:50px 20px;text-align:center;font-size:20px;background:white;border-radius:12px;margin-bottom:30px}
        .grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}
        .card{background:white;padding:20px;border-radius:12px;box-shadow:0 2px 10px #00000010}
        audio{width:100%;margin-top:12px}
        img{width:100%;border-radius:8px;margin-top:10px}
        h3{margin:0 0 10px 0}
    </style>
</head>
<body>
    <div class="box">
        <h1 align=center>🎤 语音风格迁移变声器</h1>
        <div id="drop" class="drop">✅ 拖入 WAV 音频文件到此处</div>
        <div id="result"></div>
    </div>

    <script>
        const d = document.getElementById('drop');
        d.ondragover = e => e.preventDefault();
        d.ondrop = async e => {
            e.preventDefault();
            const file = e.dataTransfer.files[0];
            d.innerText = "处理中，请稍候...";
            const fd = new FormData();
            fd.append('file', file);
            const r = await fetch('/upload', {method:'POST', body:fd});
            const j = await r.json();
            let html = "<div class='grid'>";
            for(let m of ["小孩","少女","少男","大叔"]){
                html += `
                <div class='card'>
                    <h3>${m}</h3>
                    <img src="${j.specs[m]}">
                    <audio controls src="${j.audios[m]}"></audio>
                </div>`;
            }
            html += "</div>";
            document.getElementById('result').innerHTML = html;
            d.innerText = "✅ 拖入 WAV 音频文件到此处";
        }
    </script>
</body>
</html>
    '''

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    temp = os.path.join(UPLOAD, 'temp.wav')
    file.save(temp)

    audio, sr = load_audio(temp)
    outs = convert_all(audio, sr)

    specs = {}
    audios = {}

    for name, sig in outs.items():
        img = os.path.join(SPECS, f"{name}.png")
        wav = os.path.join(OUTPUTS, f"{name}.wav")
        gen_spectrogram(sig, sr, img)
        sf.write(wav, sig, sr)
        specs[name] = f"/static/specs/{name}.png"
        audios[name] = f"/static/outputs/{name}.wav"

    return jsonify({"specs": specs, "audios": audios})



# -------------------------- 启动 --------------------------
if __name__ == '__main__':
    import webbrowser
    from threading import Timer
    def open_browser():
        webbrowser.open('http://127.0.0.1:5000')
    
    Timer(1, open_browser).start()
    app.run(debug=True, use_reloader=False)