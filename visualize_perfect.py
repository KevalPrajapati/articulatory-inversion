import numpy as np
from visualize import animate_midsagittal, plot_trajectories

def main():
    ema = np.load("outputs/a_perfect_education_ema.npy")
    
    png_path = "outputs/a_perfect_education_synthetic_trajectories.png"
    anim_path = "outputs/a_perfect_education_synthetic_midsagittal.gif"
    
    # 60fps frame_rate since the perfect data was generated at 60fps
    plot_trajectories(ema, png_path, frame_rate=60.0)
    animate_midsagittal(ema, None, anim_path, frame_rate=60.0, fps=15)
    
    print(f"Generated {png_path}")
    print(f"Generated {anim_path}")

if __name__ == "__main__":
    main()
