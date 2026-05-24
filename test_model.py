import torch
from mmcv import Config
from mmdet3d.models import build_detector

def main():
    config_path = 'configs/tr3d/tr3d_scannet_seg_20class.py' 
    
    print(f"👀 正在加载配置文件: {config_path}")
    try:
        cfg = Config.fromfile(config_path)
    except Exception as e:
        print(f"❌ 配置文件加载失败:\n{e}")
        return

    print("⏳ 正在根据配置构建模型...")
    try:
        # 1.x 版本的构建模型标准语法
        model = build_detector(
            cfg.model,
            train_cfg=cfg.get('train_cfg'),
            test_cfg=cfg.get('test_cfg')
        )
    except Exception as e:
        print(f"❌ 模型构建失败，请看详细报错:\n{e}")
        return

    print("\n" + "="*60)
    print("🎉 模型构建成功！以下是包含骨干网络和分割头的完整网络结构：")
    print("="*60 + "\n")
    
    print(model)
    
    print("\n" + "="*60)
    print("✅ 测试通过！")
    print("="*60 + "\n")

if __name__ == '__main__':
    main()