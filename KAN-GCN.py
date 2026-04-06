import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from kan import KAN  # 确保已安装 pykan
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import random
import os
import geopandas as gpd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import LineString
import seaborn as sns
import joblib
from shapely.geometry import Polygon, MultiPolygon
import warnings


warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


# >>>>>>>>>> 设置随机种子 <<<<<<<<<<
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


set_seed(42)

# 全局绘图配置
plt.rcParams['font.family'] = ['Times New Roman', 'serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 16
plt.rcParams['legend.frameon'] = False

# -----------------------------
# 1. 加载数据
# -----------------------------
df = pd.read_excel("全国各省月度环境数据整合表2.xlsx")
df['date'] = pd.to_datetime(df['date'])

df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
df['year_norm'] = (df['year'] - df['year'].min()) / (df['year'].max() - df['year'].min())

feature_cols = [
    'latitude', 'longitude',
    'soil_moisture_0_7cm', 'soil_moisture_100_289cm',
    'soil_temperature_0_7cm', 'soil_temperature_100_289cm',
    'ndvi', 'gpp', 'et',
    'month_sin', 'month_cos', 'year_norm'
]

df = df.dropna(subset=feature_cols + ['temperature_2m']).reset_index(drop=True)

# 找出所有 (year, month) 中都存在的省份
monthly_groups = df.groupby(['year', 'month'])
all_months_provinces = [set(group['province']) for _, group in monthly_groups]
common_provinces = set.intersection(*all_months_provinces)
print(f"✅ 所有月份均存在的省份数量: {len(common_provinces)}")

# 标准化
scaler_X = StandardScaler()
X_all = scaler_X.fit_transform(df[feature_cols].values)
y_all = df['temperature_2m'].values.astype(np.float32)

# -----------------------------
# 2. 构建 GADM 邻接图
# -----------------------------
df_env = pd.read_excel("全国各省月度环境数据整合表.xlsx")
provinces_in_data = set(df_env['province'].unique())
n_nodes = len(provinces_in_data)
province_to_id = {prov: i for i, prov in enumerate(sorted(provinces_in_data))}

your_to_gadm = {
    'Anhui': 'Anhui', 'Beijing': 'Beijing', 'Chongqing': 'Chongqing', 'Fujian': 'Fujian',
    'Gansu': 'Gansu', 'Guangdong': 'Guangdong', 'Guangxi': 'Guangxi', 'Guizhou': 'Guizhou',
    'Hainan': 'Hainan', 'Hebei': 'Hebei', 'Heilongjiang': 'Heilongjiang', 'Henan': 'Henan',
    'Hubei': 'Hubei', 'Hunan': 'Hunan', 'Jiangsu': 'Jiangsu', 'Jiangxi': 'Jiangxi',
    'Jilin': 'Jilin', 'Liaoning': 'Liaoning', 'Nei Mongol': 'Nei Mongol', 'Ningxia Hui': 'Ningxia Hui',
    'Qinghai': 'Qinghai', 'Shaanxi': 'Shaanxi', 'Shandong': 'Shandong', 'Shanghai': 'Shanghai',
    'Shanxi': 'Shanxi', 'Sichuan': 'Sichuan', 'Tianjin': 'Tianjin', 'Xinjiang Uygur': 'Xinjiang Uygur',
    'Xizang': 'Xizang', 'Yunnan': 'Yunnan', 'Zhejiang': 'Zhejiang'
}
gadm_to_your = {v: k for k, v in your_to_gadm.items()}

gdf = gpd.read_file("./gadm41_CHN_shp/gadm41_CHN_1.shp")

valid_rows = []
for idx, row in gdf.iterrows():
    gadm_name = row['NAME_1']
    if gadm_name in gadm_to_your:
        your_name = gadm_to_your[gadm_name]
        if your_name in provinces_in_data:
            new_row = row.copy()
            new_row['province'] = your_name
            valid_rows.append(new_row)

gdf_valid_gadm = gpd.GeoDataFrame(valid_rows).reset_index(drop=True)
gdf_valid_gadm = gdf_valid_gadm.dissolve(by='province').reset_index()
n = len(gdf_valid_gadm)

G = nx.Graph()
for _, row in gdf_valid_gadm.iterrows():
    G.add_node(row['province'])

geoms = gdf_valid_gadm.geometry.tolist()
provinces_list = gdf_valid_gadm['province'].tolist()

for i in range(n):
    for j in range(i + 1, n):
        if geoms[i].boundary.intersects(geoms[j].boundary):
            G.add_edge(provinces_list[i], provinces_list[j])

for prov in provinces_in_data:
    if prov not in G.nodes():
        G.add_node(prov)

edge_index_list = []
for u, v in G.edges():
    i, j = province_to_id[u], province_to_id[v]
    edge_index_list.extend([[i, j], [j, i]])
edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()

print(f"✅ 构建了基于 GADM 的邻接图：{G.number_of_nodes()} 个节点，{G.number_of_edges()} 条边")

# -----------------------------
# 3. 加载标准中国地图数据
# -----------------------------
print("🔽 正在加载标准中国省级边界数据（含九段线）...")
prov_url = "https://geo.datav.aliyun.com/areas_v3/bound/100000_full.json"
gdf_all = gpd.read_file(prov_url)

# === 自动识别并提取九段线 ===
if gdf_all.iloc[-1]['adcode'] == '100000_JD' or 'JD' in str(gdf_all.iloc[-1].get('name', '')):
    print("✅ 已自动识别并加载官方九段线数据")
    gdf_nine_dash = gpd.GeoDataFrame({'geometry': [gdf_all.iloc[-1].geometry]}, crs=gdf_all.crs)
    gdf_prov = gdf_all.iloc[:-1].copy()
else:
    print("⚠️ 未在默认位置找到九段线，尝试搜索...")
    mask = gdf_all['name'].astype(str).str.contains('九段|JD', na=False)
    if mask.any():
        gdf_nine_dash = gpd.GeoDataFrame({'geometry': gdf_all[mask].geometry}, crs=gdf_all.crs)
        gdf_prov = gdf_all[~mask].copy()
    else:
        print("❌ 警告：未找到九段线数据，将仅绘制省份边界")
        gdf_nine_dash = gpd.GeoDataFrame(columns=['geometry'], crs=gdf_all.crs)
        gdf_prov = gdf_all.copy()

# 中英文名称映射（用于匹配数据）
name_mapping = {
    '北京市': 'Beijing', '天津市': 'Tianjin', '河北省': 'Hebei', '山西省': 'Shanxi',
    '内蒙古自治区': 'Nei Mongol', '辽宁省': 'Liaoning', '吉林省': 'Jilin', '黑龙江省': 'Heilongjiang',
    '上海市': 'Shanghai', '江苏省': 'Jiangsu', '浙江省': 'Zhejiang', '安徽省': 'Anhui',
    '福建省': 'Fujian', '江西省': 'Jiangxi', '山东省': 'Shandong', '河南省': 'Henan',
    '湖北省': 'Hubei', '湖南省': 'Hunan', '广东省': 'Guangdong', '广西壮族自治区': 'Guangxi',
    '海南省': 'Hainan', '重庆市': 'Chongqing', '四川省': 'Sichuan', '贵州省': 'Guizhou',
    '云南省': 'Yunnan', '西藏自治区': 'Xizang', '陕西省': 'Shaanxi', '甘肃省': 'Gansu',
    '青海省': 'Qinghai', '宁夏回族自治区': 'Ningxia Hui', '新疆维吾尔自治区': 'Xinjiang Uygur',
    '台湾省': 'Taiwan', '香港特别行政区': 'Hong Kong', '澳门特别行政区': 'Macau'
}
gdf_prov['province_en'] = gdf_prov['name'].map(name_mapping)

# 保留所有有名称映射的省份几何（用于绘图）
gdf_valid = gdf_prov[gdf_prov['province_en'].notna()].reset_index(drop=True)
gdf_valid['has_data'] = gdf_valid['province_en'].isin(common_provinces)
gdf_valid['centroid'] = gdf_valid.geometry.centroid
print(f"✅ 标准地图加载完成！共包含 {len(gdf_valid)} 个省级行政单元（含台湾省）")

# -----------------------------
# 4. 构建图序列
# -----------------------------
df['node_id'] = df['province'].map(province_to_id)

graphs = []
for (year, month), group in df.groupby(['year', 'month']):
    if len(group) != n_nodes:
        continue
    x = torch.tensor(X_all[group.index], dtype=torch.float)
    y = torch.tensor(y_all[group.index], dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, y=y, year=year, month=month)
    graphs.append(data)

# >>>>>>>>>> 三段式时间划分 <<<<<<<<<<
train_graphs = [g for g in graphs if 2005 <= g.year <= 2018]  # 训练
val_graphs = [g for g in graphs if g.year in (2019, 2020)]  # 验证
test_graphs = [g for g in graphs if g.year in (2021, 2022)]  # 测试

train_loader = DataLoader(train_graphs, batch_size=12, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=12, shuffle=False)
test_loader = DataLoader(test_graphs, batch_size=12, shuffle=False)


# -----------------------------
# 5. 定义 GraphKAN 模型（保持原有）
# -----------------------------
class GraphKAN(torch.nn.Module):
    def __init__(self, input_dim, hidden_gcn=64, kan_width=[64, 32, 1]):
        super().__init__()
        self.gcn1 = GCNConv(input_dim, hidden_gcn)
        self.gcn2 = GCNConv(hidden_gcn, hidden_gcn)
        self.kan = KAN(width=kan_width, grid=5, k=3)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        batch_size = data.y.size(0) // n_nodes

        x = F.relu(self.gcn1(x, edge_index))
        x = F.relu(self.gcn2(x, edge_index))  # [B*N, hidden_gcn]

        # 重排为 [N, B, D] 以对每个省份独立过 KAN
        x = x.view(batch_size, n_nodes, -1).permute(1, 0, 2)  # [N, B, D]

        out_list = []
        for i in range(n_nodes):
            # KAN 输入形状: [B, D] → 输出 [B, 1]
            out_i = self.kan(x[i])  # 自动处理 batch
            out_list.append(out_i.squeeze(-1))  # [B]
        out = torch.stack(out_list, dim=1)  # [B, N]
        return out


# -----------------------------
# 6. 训练设置 + 早停（保持原有）
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GraphKAN(input_dim=len(feature_cols)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = torch.nn.MSELoss()


def train_one_epoch():
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        y = data.y.view(-1, n_nodes)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


@torch.no_grad()
def evaluate(loader):
    model.eval()
    preds, trues = [], []
    for data in loader:
        data = data.to(device)
        out = model(data)
        y = data.y.view(-1, n_nodes)
        preds.append(out.cpu())
        trues.append(y.cpu())
    preds = torch.cat(preds, dim=0).numpy().flatten()
    trues = torch.cat(trues, dim=0).numpy().flatten()
    rmse = np.sqrt(mean_squared_error(trues, preds))
    mae = mean_absolute_error(trues, preds)
    r2 = r2_score(trues, preds)
    return rmse, mae, r2


# -----------------------------
# 7. 带早停的训练
# -----------------------------
print("Start training GraphKAN with early stopping...")
best_val_r2 = -np.inf
patience = 20
trigger_times = 0
best_model_state = None

for epoch in range(200):
    train_loss = train_one_epoch()
    val_rmse, val_mae, val_r2 = evaluate(val_loader)

    if val_r2 > best_val_r2:
        best_val_r2 = val_r2
        trigger_times = 0
        best_model_state = model.state_dict().copy()
    else:
        trigger_times += 1

    print(f"Epoch {epoch + 1:03d} | Train Loss: {train_loss:.4f} | "
          f"Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f} | Val R²: {val_r2:.4f}")

    if trigger_times >= patience:
        print(f"🛑 Early stopping at epoch {epoch + 1}")
        break

# 加载最佳模型
model.load_state_dict(best_model_state)
torch.save(model.state_dict(), "best_graphkan_model.pth")

# -----------------------------
# 8. 最终三段评估（保持原有）
# -----------------------------
train_rmse, train_mae, train_r2 = evaluate(train_loader)
val_rmse, val_mae, val_r2 = evaluate(val_loader)
test_rmse, test_mae, test_r2 = evaluate(test_loader)

print("\n" + "=" * 60)
print("📊 FINAL PERFORMANCE OF GraphKAN (Three-Split Evaluation)")
print("=" * 60)
print(f"Train (2005–2018):  RMSE={train_rmse:.4f}, MAE={train_mae:.4f}, R²={train_r2:.4f}")
print(f"Val   (2019–2020):  RMSE={val_rmse:.4f},   MAE={val_mae:.4f},   R²={val_r2:.4f}")
print(f"Test  (2021–2022):  RMSE={test_rmse:.4f},   MAE={test_mae:.4f},   R²={test_r2:.4f}")
print("=" * 60)

# -----------------------------
# 9. 保存元数据（保持原有）
# -----------------------------
meta = {
    'province_to_id': province_to_id,
    'id_to_province': {v: k for k, v in province_to_id.items()},
    'scaler_X': scaler_X,
    'feature_cols': feature_cols,
    'edge_index': edge_index.cpu(),
    'n_nodes': n_nodes,
    'common_provinces': sorted(common_provinces),
    'your_to_gadm': your_to_gadm,
    'gadm_to_your': gadm_to_your,
}
joblib.dump(meta, "graphkan_meta.pkl")
print("✅ 模型和元数据已保存：best_graphkan_model.pth, graphkan_meta.pkl")


# -----------------------------
# 10. 标准中国地图可视化辅助函数（来自第二段）
# -----------------------------
def plot_china_base(ax, gdf_prov, gdf_nine_dash, title="China",
                    data_col=None, cmap='YlOrRd', missing_color='lightgray'):
    """
    绘图辅助函数：南海九段线直接绘制在主图对应位置（非 inset）

    Parameters:
    -----------
    ax : matplotlib axis
        绘图轴对象
    gdf_prov : GeoDataFrame
        省级行政区几何数据
    gdf_nine_dash : GeoDataFrame
        九段线几何数据
    title : str
        地图标题
    data_col : str, optional
        用于着色渲染的数据列名
    cmap : str
        颜色映射方案
    missing_color : str
        无数据区域的填充颜色
    """

    # 1. 绘制主体省份（区分有数据/无数据）
    if data_col and data_col in gdf_prov.columns:
        gdf_with_data = gdf_prov[gdf_prov[data_col].notna()]
        gdf_no_data = gdf_prov[gdf_prov[data_col].isna()]

        if not gdf_with_data.empty:
            gdf_with_data.plot(
                ax=ax, column=data_col, cmap=cmap,
                edgecolor='gray', linewidth=0.3, alpha=0.95,
                legend=True, legend_kwds={'label': "MAE (°C)", 'orientation': "horizontal",
                                          'shrink': 0.6, 'pad': 0.05}
            )
        if not gdf_no_data.empty:
            gdf_no_data.plot(
                ax=ax, facecolor=missing_color, edgecolor='gray',
                linewidth=0.4, alpha=0.7, hatch='///'
            )
    else:
        gdf_prov.plot(ax=ax, facecolor='none', edgecolor='gray', linewidth=0.5)

    # 2. 核心修改：直接在主图上绘制九段线（南海区域）
    if not gdf_nine_dash.empty:
        # 提取九段线几何并绘制（兼容多种几何类型）
        for geom in gdf_nine_dash.geometry:
            if geom.geom_type == 'MultiLineString':
                for line in geom.geoms:
                    ax.plot(*line.xy, color='black', linewidth=0.8, alpha=0.9)
            elif geom.geom_type == 'LineString':
                ax.plot(*geom.xy, color='black', linewidth=0.8, alpha=0.9)
            elif geom.geom_type in ['Polygon', 'MultiPolygon']:
                if geom.geom_type == 'Polygon':
                    ax.plot(*geom.exterior.xy, color='black', linewidth=0.8, alpha=0.9)
                else:
                    for poly in geom.geoms:
                        ax.plot(*poly.exterior.xy, color='black', linewidth=0.8, alpha=0.9)

    # 3. 设置主图范围和样式
    ax.set_xlim(70, 138)
    ax.set_ylim(0, 55)
    ax.set_title(title, fontsize=12)
    ax.set_axis_off()


# -----------------------------
# 11. 测试集预测与完整地图可视化
# -----------------------------
@torch.no_grad()
def get_preds(loader):
    model.eval()
    preds, trues = [], []
    for data in loader:
        data = data.to(device)
        out = model(data)
        y = data.y.view(-1, n_nodes)
        preds.append(out.cpu())
        trues.append(y.cpu())
    return torch.cat(preds).numpy().flatten(), torch.cat(trues).numpy().flatten()


preds_test, trues_test = get_preds(test_loader)

# 创建测试集 DataFrame 用于空间分析
test_df = df[(df['year'].isin([2021, 2022])) & (df['province'].isin(common_provinces))].copy()
test_df = test_df.sort_values(['year', 'month', 'province']).reset_index(drop=True)
test_df['pred_temp'] = preds_test
test_df['abs_error'] = np.abs(test_df['temperature_2m'] - test_df['pred_temp'])

# >>>>> 空间误差热力图（使用标准中国地图） <<<<<
province_mae = test_df.groupby('province')['abs_error'].mean().reset_index()
province_mae.columns = ['province_en', 'mae']
gdf_plot = gdf_valid.merge(province_mae, on='province_en', how='left')

fig, ax = plt.subplots(1, 1, figsize=(14, 10))

gdf_with_data = gdf_plot[gdf_plot['mae'].notna()]
gdf_no_data = gdf_plot[gdf_plot['mae'].isna()]

if not gdf_with_data.empty:
    gdf_with_data.plot(
        column='mae', cmap='YlOrRd', legend=True,
        edgecolor='black', linewidth=0.3, alpha=0.95, ax=ax,
        legend_kwds={'label': "MAE (°C)", 'orientation': "horizontal", 'shrink': 0.6, 'pad': 0.05}
    )

if not gdf_no_data.empty:
    gdf_no_data.plot(
        ax=ax, facecolor='lightgray', edgecolor='gray',
        linewidth=0.4, alpha=0.7, hatch='///', label='No Data'
    )

# 添加省份标签
for idx, row in gdf_plot.iterrows():
    if row.geometry.area > 1.0 and row['province_en'] in common_provinces:
        ax.text(row.centroid.x, row.centroid.y, row.province_en,
                fontsize=14, ha='center', va='center', color='darkblue', weight='semibold')

# 添加无数据图例
if not gdf_no_data.empty:
    no_data_patch = mpatches.Patch(facecolor='lightgray', edgecolor='gray',
                                   hatch='///', label='No Data')
    ax.legend(handles=[no_data_patch], loc='lower left', fontsize=16, frameon=False)

# 调用修改版绘图函数（九段线直接绘制在主图）
plot_china_base(ax, gdf_valid, gdf_nine_dash, title='Spatial MAE Distribution (Test Set 2021-2022)')
plt.tight_layout()
plt.savefig("spatial_mae_map_standard.png", dpi=300, bbox_inches='tight')
plt.show()
print("✅ 空间误差分布图已保存（含完整中国地图及九段线）")

# >>>>> LISA 空间自相关分析（使用标准中国地图） <<<<<
print("\n🌍 正在执行LISA空间自相关分析...")
try:
    import libpysal
    from esda.moran import Moran_Local
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "esda", "libpysal", "-q"])
    import libpysal
    from esda.moran import Moran_Local

from scipy.spatial.distance import cdist

# 使用标准地图数据进行 LISA 分析
gdf_lisa = gdf_valid.merge(province_mae, on='province_en', how='left')
gdf_lisa_data = gdf_lisa[gdf_lisa['province_en'].isin(common_provinces)].copy()

# 基于 Queen 邻接关系构建空间权重矩阵
w_queen = libpysal.weights.Queen.from_dataframe(gdf_lisa_data.set_index('province_en'), use_index=True)
islands = [i for i, neigh in enumerate(w_queen.neighbors) if len(neigh) == 0]

if islands:
    print(f"发现 {len(islands)} 个孤立岛屿，已自动连接")
    centroids = np.array([(c.x, c.y) for c in gdf_lisa_data['centroid']])
    for idx in islands:
        dists = cdist([centroids[idx]], centroids)[0]
        dists[idx] = np.inf
        nearest_idx = np.argmin(dists)
        w_queen.neighbors[idx].append(nearest_idx)
        w_queen.neighbors[nearest_idx].append(idx)

mae_values = gdf_lisa_data['mae'].values
lisa = Moran_Local(mae_values, w_queen, transformation='r', permutations=999)
lisa_sig = lisa.q.copy()
lisa_sig[lisa.p_sim > 0.05] = 0

cluster_map = {0: 'NS', 1: 'HH', 2: 'LH', 3: 'LL', 4: 'HL'}
gdf_lisa_data['lisa_cluster'] = [cluster_map[x] for x in lisa_sig]

fig, ax = plt.subplots(1, 1, figsize=(14, 10))
cmap = {'NS': '#e0e0e0', 'HH': '#d7191c', 'LH': '#abd9e9', 'LL': '#2c7bb6', 'HL': '#fdae61'}
colors = gdf_lisa_data['lisa_cluster'].map(cmap)

gdf_lisa_data.plot(color=colors, edgecolor='black', linewidth=0.3, ax=ax)

gdf_lisa_no_data = gdf_lisa[~gdf_lisa['province_en'].isin(common_provinces)]
if not gdf_lisa_no_data.empty:
    gdf_lisa_no_data.plot(ax=ax, facecolor='lightgray', edgecolor='gray',
                          linewidth=0.4, alpha=0.7, hatch='///')

legend_elements = [Patch(facecolor=cmap[k], label=k) for k in ['HH', 'HL', 'LL', 'LH', 'NS']]
if not gdf_lisa_no_data.empty:
    legend_elements.append(Patch(facecolor='lightgray', edgecolor='gray', hatch='///', label='No Data'))
ax.legend(handles=legend_elements, loc='lower left', title="LISA Cluster", fontsize=16)

for idx, row in gdf_lisa_data.iterrows():
    if row.geometry.area > 1.5:
        ax.text(row.centroid.x, row.centroid.y, row.province_en, fontsize=14, ha='center', color='black')

# 调用修改版绘图函数添加九段线
plot_china_base(ax, gdf_valid, gdf_nine_dash, title='LISA Clusters of MAE (Test Set 2021-2022)')
plt.tight_layout()
plt.savefig("lisa_mae_clusters_standard.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n📊 LISA聚类结果统计:")
print(gdf_lisa_data['lisa_cluster'].value_counts())


plt.figure(figsize=(6, 6))
sns.scatterplot(x=trues_test, y=preds_test, alpha=0.6, s=20)
plt.plot([trues_test.min(), trues_test.max()], [trues_test.min(), trues_test.max()], 'r--', lw=2)
rmse = np.sqrt(mean_squared_error(trues_test, preds_test))
mae = mean_absolute_error(trues_test, preds_test)
r2 = r2_score(trues_test, preds_test)
plt.text(0.05, 0.9, f'R² = {r2:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}',
         transform=plt.gca().transAxes, fontsize=12)
plt.xlabel('Observed Temperature (°C)')
plt.ylabel('Predicted Temperature (°C)')
plt.title('GraphKAN: Test Set (2021–2022)')
plt.tight_layout()
plt.savefig("graphkan_test_obs_vs_pred.png", dpi=300, bbox_inches='tight')
plt.close()