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
            
            # Use json to properly traverse and fix
            config_dict = json.loads(config_str)
            
            def fix_dtype(d):
                if isinstance(d, dict):
                    if 'dtype' in d and isinstance(d['dtype'], dict) and d['dtype'].get('class_name') == 'DTypePolicy':
                        d['dtype'] = d['dtype'].get('config', {}).get('name', 'float32')
                    if 'synchronized' in d:
                        del d['synchronized']
                    for k, v in d.items():
                        fix_dtype(v)
                elif isinstance(d, list):
                    for item in d:
                        fix_dtype(item)

            fix_dtype(config_dict)
            
            new_config_str = json.dumps(config_dict)
            
            if isinstance(model_config, bytes):
                f.attrs['model_config'] = new_config_str.encode('utf-8')
            else:
                f.attrs['model_config'] = new_config_str
            print(f"Successfully fixed dtype policy in {path}")
    except Exception as e:
        print(f"Error fixing {path}: {e}")

base_dir = os.path.dirname(os.path.abspath(__file__))
fix_h5(os.path.join(base_dir, 'b_tumor_model.h5'))
fix_h5(os.path.join(base_dir, 'alzheimer_model.h5'))
