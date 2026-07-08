import json
import numpy as np

def main():
    with open('viewer/a_perfect_education_target.json') as f:
        data = json.load(f)

    frames = data['frames']
    ema_array = np.array(frames, dtype=np.float32)

    output_path = 'outputs/a_perfect_education_ema.npy'
    np.save(output_path, ema_array)
    print(f"Saved {output_path} with shape {ema_array.shape}")

if __name__ == "__main__":
    main()
