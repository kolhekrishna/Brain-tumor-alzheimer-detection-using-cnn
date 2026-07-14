import h5py
import json
import os

def fix_h5(path):
    print(f"Fixing {path}...")
    try:
        with h5py.File(path, 'r+') as f:
            model_config = f.attrs.get('model_config')
            if model_config is None:
                print("No model_config found")
                return
            if isinstance(model_config, bytes):
                config_str = model_config.decode('utf-8')
            else:
                config_str = model_config
                
            config_str = config_str.replace('"batch_shape"', '"batch_input_shape"')
            
            if isinstance(model_config, bytes):
                f.attrs['model_config'] = config_str.encode('utf-8')
            else:
                f.attrs['model_config'] = config_str
            print(f"Successfully fixed {path}")
    except Exception as e:
        print(f"Error fixing {path}: {e}")

base_dir = os.path.dirname(os.path.abspath(__file__))
fix_h5(os.path.join(base_dir, 'b_tumor_model.h5'))
fix_h5(os.path.join(base_dir, 'alzheimer_model.h5'))
