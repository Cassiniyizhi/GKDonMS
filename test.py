import dgl
from dgl.data import (
    CoraGraphDataset,
    CiteseerGraphDataset,
    WikiCSDataset,
    AmazonCoBuyComputerDataset
)

def test_dgl_dataset_download(dataset_name):
    """
    使用 DGL 内置数据集类下载并验证数据集
    :param dataset_name: 数据集名称，支持 'cora', 'citeseer', 'wikics', 'amazon_co_buy_computer'
    """
    # 映射数据集名称到对应的 DGL 数据集类
    dataset_mapping = {
        'cora': CoraGraphDataset,
        'citeseer': CiteseerGraphDataset,
        'wikics': WikiCSDataset,
        'amazon_co_buy_computer': AmazonCoBuyComputerDataset
    }
    
    if dataset_name not in dataset_mapping:
        print(f"不支持的数据集: {dataset_name}，支持的数据集为: {list(dataset_mapping.keys())}")
        return
    
    try:
        print(f"开始下载/加载 {dataset_name} 数据集...")
        # DGL 数据集类实例化时会自动检查缓存，若不存在则从官方源下载
        dataset = dataset_mapping[dataset_name]()
        
        # 验证数据集加载成功
        graph = dataset[0]  # DGL 数据集通常返回一个图列表，单图数据集取第一个元素
        print(f"{dataset_name} 数据集加载成功!")
        print(f"基本信息:")
        print(f"  节点数: {graph.num_nodes()}")
        print(f"  边数: {graph.num_edges()}")
        print(f"  特征维度: {graph.ndata['feat'].shape[1]}")
        print(f"  类别数: {graph.ndata['label'].max().item() + 1}")
        print(f"  数据缓存路径: {dataset.save_path}")  # 显示 DGL 缓存路径
        
    except Exception as e:
        print(f"下载/加载失败: {str(e)}")
        print("可能的解决方法:")
        print("1. 检查网络连接")
        print("2. 手动清除缓存后重试: rm -rf ~/.dgl (Linux/Mac) 或删除 C:\\Users\\<用户名>\\.dgl (Windows)")
        print("3. 确认数据集名称正确")

if __name__ == "__main__":
    # 测试下载 WikiCS 数据集（可替换为其他支持的数据集名称）
    test_dgl_dataset_download('wikics')
    # 如需测试其他数据集，取消注释以下行
    # test_dgl_dataset_download('cora')
    # test_dgl_dataset_download('citeseer')
    # test_dgl_dataset_download('amazon_co_buy_computer')
