from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
import soundfile as sf
from noise_reducer import deess, make_output_path, reduce_noise

def paths():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for suffix in ['', '_2', '_3']:
            name = make_output_path(Path('take.mp3'), root, output_ext='wav')
            assert name.name == f'take_cleaned{suffix}.wav'
            name.touch(exist_ok=False)
        print('PASS paths | 3 unique WAV names | last: take_cleaned_3.wav')

def stereo():
    x, rate = sf.read('test_noisy.wav', always_2d=True)
    left = x[:, 0]
    right = left[::-1].copy()
    result = reduce_noise(np.column_stack([left, right]), rate)
    assert result.shape == (len(left), 2) and np.isfinite(result).all()
    expected = np.column_stack([reduce_noise(ch, rate) for ch in (left, right)])
    assert not np.allclose(expected[:, 0], expected[:, 1])
    np.testing.assert_allclose(result, expected, atol=1e-7, rtol=0)
    print(f'PASS stereo | {len(left)} frames | max error {np.max(abs(result-expected)):.2e}')

def spectrum():
    data, rate = sf.read('test_sibilance.wav', always_2d=True)
    x = data[:, 0]
    y = deess(x, rate)
    freq = np.fft.rfftfreq(len(x), 1/rate)
    def change(lo, hi):
        mask = (freq >= lo) & (freq < hi)
        def power(z):
            return np.sum(abs(np.fft.rfft(z)[mask])**2)
        return 10*np.log10(power(y)/power(x))
    high, low = change(4000, 9000), change(100, 2000)
    print(f'4-9 kHz: {high:+.2f} dB | 100-2000 Hz: {low:+.2f} dB')
    assert high < -0.5 and abs(low) < 0.5
    print('PASS spectrum | selective attenuation')

{'paths': paths, 'stereo': stereo, 'spectrum': spectrum}[sys.argv[1]]()
