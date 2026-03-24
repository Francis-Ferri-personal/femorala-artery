import subprocess
import argparse
import sys
import os

def run_folds(folds, gpu, config):
    for fold in folds:
        print(f"\n{'='*60}")
        print(f" STARTING TRAINING: FOLD {fold} ON GPU {gpu}")
        print(f"{'='*60}\n")
        
        cmd = [
            sys.executable, "train.py",
            "--config", config,
            "--fold", str(fold),
            "--gpu", str(gpu)
        ]
        
        try:
            # Run the training and wait for it to finish
            process = subprocess.Popen(cmd)
            process.wait()
            
            if process.returncode != 0:
                print(f"\n[!] Training failed for fold {fold} with exit code {process.returncode}")
                # Optional: break if one fold fails
                # break
            else:
                print(f"\n[√] Successfully completed fold {fold}")
                
        except KeyboardInterrupt:
            print("\n[!] Sequential training interrupted by user.")
            process.terminate()
            break
        except Exception as e:
            print(f"\n[!] An error occurred: {e}")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multiple training folds in sequence.")
    parser.add_argument("--folds", type=int, nargs="+", default=[2, 3, 4], help="Folds to run (e.g. 2 3 4)")
    parser.add_argument("--gpu", type=str, default="1", help="GPU ID to use")
    parser.add_argument("--config", type=str, default="config/baseline.yaml", help="Path to config file")
    
    args = parser.parse_args()
    
    # Verify train.py exists in current directory
    if not os.path.exists("train.py"):
        print("Error: train.py not found in the current directory. Please run this script from the project root.")
        sys.exit(1)
        
    run_folds(args.folds, args.gpu, args.config)

