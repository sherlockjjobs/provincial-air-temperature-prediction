import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from kan import KAN
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import geopandas as gpd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Patch, Rectangle
from shapely.geometry import LineString
import random
import os
import warnings
import joblib
import seaborn as sns


warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


# >>>>>>>>>> 随机种子固定 <<<<<<<<<<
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


set_seed(42)  # 固定种子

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

# 添加时间周期编码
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

# >>>>>>>>>> 关键：找出所有 (year, month) 中都存在的省份 <<<<<<<<<<
monthly_groups = df.groupby(['year', 'month'])
all_months_provinces = [set(group['province']) for _, group in monthly_groups]
if not all_months_provinces:
    raise ValueError("数据为空！")

common_provinces = set.intersection(*all_months_provinces)
print(f"✅ 所有月份均存在的省份数量: {len(common_provinces)}")
print("省份列表:", sorted(common_provinces))

# 标准化特征
scaler_X = StandardScaler()
X_all = scaler_X.fit_transform(df[feature_cols].values)
y_all = df['temperature_2m'].values.astype(np.float32)

# -----------------------------
# 2. 加载标准中国地图数据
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

# 中英文名称映射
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

# === 🔧 修复：保留所有有名称映射的省份几何（用于绘图），但数据映射仅用有数据的省份 ===
gdf_valid = gdf_prov[gdf_prov['province_en'].notna()].reset_index(drop=True)
gdf_valid['has_data'] = gdf_valid['province_en'].isin(common_provinces)
gdf_valid['centroid'] = gdf_valid.geometry.centroid
print(f"✅ 标准地图加载完成！共包含 {len(gdf_valid)} 个省级行政单元（含台湾省）")

# === 🔧 核心修复：创建专用数据映射（仅包含有数据的省份）===
data_provinces = sorted(common_provinces)  # 确保顺序一致
data_province_to_id = {prov: i for i, prov in enumerate(data_provinces)}
n_data_nodes = len(data_provinces)
print(f"✅ 数据节点映射创建完成：{n_data_nodes} 个节点")

# -----------------------------
# 3. 邻接图构建（仅基于有数据的省份，确保索引一致）
# -----------------------------
G = nx.Graph()
G.add_nodes_from(data_provinces)

# 获取有数据省份的几何用于邻接判断
gdf_data = gdf_valid[gdf_valid['province_en'].isin(common_provinces)].copy()
geoms = gdf_data.geometry.tolist()
provinces_list = gdf_data['province_en'].tolist()

print("🔄 正在构建邻接关系（仅数据省份）...")
for i in range(len(gdf_data)):
    for j in range(i + 1, len(gdf_data)):
        if geoms[i].touches(geoms[j]) or geoms[i].intersects(geoms[j]):
            G.add_edge(provinces_list[i], provinces_list[j])

# 手动补充岛屿省份邻接（确保图连通性）
island_adj = {
    'Taiwan': 'Fujian',
    'Hainan': 'Guangdong',
    'Hong Kong': 'Guangdong',
    'Macau': 'Guangdong'
}
for island, mainland in island_adj.items():
    if island in G.nodes and mainland in G.nodes:
        G.add_edge(island, mainland)

# === 🔧 核心修复：使用 data_province_to_id 构建 edge_index ===
edge_index_list = []
for u, v in G.edges():
    i, j = data_province_to_id[u], data_province_to_id[v]
    edge_index_list.append([i, j])
    edge_index_list.append([j, i])  # 无向图
edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()

print(f"✅ 邻接图构建完成：{G.number_of_nodes()} 个节点，{G.number_of_edges()} 条边")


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

    # 2. 🔧 核心修改：直接在主图上绘制九段线（南海区域）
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

        # 添加南海区域视觉引导框（虚线框 + 标签）
        # 标准中国地图南海区域范围：经度 103-126°, 纬度 -5-26°
        south_box = Rectangle(
            (103, -5), 23, 31,
            fill=False, edgecolor='gray', linestyle='--',
            linewidth=0.6, alpha=0, transform=ax.transData
        )
        ax.add_patch(south_box)

        # 添加"南海诸岛"标签（位置可微调）
        ax.text(114.5, 8, 'South China Sea Islands',
                fontsize=10, ha='center', va='bottom',
                color='gray', alpha=0, style='italic',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor='gray', alpha=0))

    # 3. 设置主图范围和样式
    ax.set_xlim(70, 138)
    ax.set_ylim(0, 55)
    ax.set_title(title, fontsize=12)
    ax.set_axis_off()


# -----------------------------
# 5. 可视化图结构
# -----------------------------
plt.figure(figsize=(14, 10))
ax = plt.gca()
pos = {row['province_en']: (row['centroid'].x, row['centroid'].y) for _, row in gdf_valid.iterrows()}
# 仅绘制有数据的节点
nx.draw(G, pos, ax=ax, with_labels=True, node_size=80, font_family='Times New Roman',
        font_size=14, node_color="lightgreen", edge_color="darkgray", alpha=0.9)
plot_china_base(ax, gdf_valid, gdf_nine_dash, title="")
plt.tight_layout()
plt.savefig("china_adjacency_graph_standard.png", dpi=300, bbox_inches='tight')
plt.show()
print("✅ 邻接图已保存！")

# -----------------------------
# 6. 按月份组织成图序列（🔧 核心修复：确保节点顺序一致）
# -----------------------------
df['node_id'] = df['province'].map(data_province_to_id)  # 使用新映射

graphs = []
for (year, month), group in df.groupby(['year', 'month']):
    # 仅保留完整月份且省份集合完全匹配
    if set(group['province']) != common_provinces:
        continue
    # === 🔧 核心修复：按 data_provinces 顺序重排，确保与 edge_index 一致 ===
    group_sorted = group.set_index('province').loc[data_provinces].reset_index()

    x = torch.tensor(scaler_X.transform(group_sorted[feature_cols].values), dtype=torch.float)
    y = torch.tensor(group_sorted['temperature_2m'].values, dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, y=y, year=year, month=month)
    graphs.append(data)

print(f"✅ 构建完成 {len(graphs)} 个图样本")

# 划分训练/验证
train_graphs = [g for g in graphs if 2005 <= g.year <= 2018]
val_graphs = [g for g in graphs if g.year in (2019, 2020)]

train_loader = DataLoader(train_graphs, batch_size=12, shuffle=True)
val_loader = DataLoader(val_graphs, batch_size=12, shuffle=False)


# -----------------------------
# 7. 定义 GraphMLP 模型（🔧 使用 n_data_nodes）
# -----------------------------
class GraphMLP(torch.nn.Module):
    def __init__(self, input_dim, hidden_gcn=64, mlp_hidden=[64, 32]):
        super().__init__()
        self.gcn1 = GCNConv(input_dim, hidden_gcn)
        self.gcn2 = GCNConv(hidden_gcn, hidden_gcn)

        layers = []
        in_dim = hidden_gcn
        for h in mlp_hidden:
            layers.append(torch.nn.Linear(in_dim, h))
            layers.append(torch.nn.ReLU())
            in_dim = h
        layers.append(torch.nn.Linear(in_dim, 1))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        # === 🔧 核心修复：使用 n_data_nodes 计算 batch_size ===
        batch_size = x.size(0) // n_data_nodes
        x = F.relu(self.gcn1(x, edge_index))
        x = F.relu(self.gcn2(x, edge_index))
        out = self.mlp(x)
        out = out.view(batch_size, n_data_nodes)
        return out


# -----------------------------
# 8. 训练设置
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GraphMLP(input_dim=len(feature_cols)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = torch.nn.MSELoss()


def train():
    model.train()
    total_loss = 0
    for data in train_loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        # === 🔧 使用 n_data_nodes ===
        y = data.y.view(-1, n_data_nodes)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


@torch.no_grad()
def validate():
    model.eval()
    preds, trues = [], []
    for data in val_loader:
        data = data.to(device)
        out = model(data)
        y = data.y.view(-1, n_data_nodes)
        preds.append(out.cpu())
        trues.append(y.cpu())
    preds = torch.cat(preds, dim=0).numpy()
    trues = torch.cat(trues, dim=0).numpy()
    preds_flat = preds.flatten()
    trues_flat = trues.flatten()
    rmse = np.sqrt(mean_squared_error(trues_flat, preds_flat))
    mae = mean_absolute_error(trues_flat, preds_flat)
    r2 = r2_score(trues_flat, preds_flat)
    return rmse, mae, r2


# -----------------------------
# 9. 训练循环
# -----------------------------
print("Start training...")
for epoch in range(200):
    loss = train()
    val_rmse, val_mae, val_r2 = validate()
    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1:03d} | Train Loss: {loss:.4f} | "
              f"Val RMSE: {val_rmse:.4f} | Val MAE: {val_mae:.4f} | Val R²: {val_r2:.4f}")

print("Training finished.")

# -----------------------------
# 10. 保存模型和元数据
# -----------------------------
torch.save(model.state_dict(), "graphmlp_model.pth")

meta = {
    'data_province_to_id': data_province_to_id,
    'id_to_data_province': {v: k for k, v in data_province_to_id.items()},
    'scaler_X': scaler_X,
    'feature_cols': feature_cols,
    'edge_index': edge_index.cpu(),
    'n_data_nodes': n_data_nodes,
    'common_provinces': sorted(common_provinces),
    'name_mapping': name_mapping,
    'gdf_valid': gdf_valid,
    'gdf_nine_dash': gdf_nine_dash,
    'data_provinces': data_provinces  # 新增：保存顺序列表
}
joblib.dump(meta, "graphmlp_meta.pkl")
print("✅ 模型和元数据已保存！")


# -----------------------------
# 11. 评估与可视化
# -----------------------------
@torch.no_grad()
def evaluate_on_loader(loader):
    model.eval()
    preds, trues = [], []
    for data in loader:
        data = data.to(device)
        out = model(data)
        y = data.y.view(-1, n_data_nodes)
        preds.append(out.cpu())
        trues.append(y.cpu())
    preds = torch.cat(preds, dim=0).numpy().flatten()
    trues = torch.cat(trues, dim=0).numpy().flatten()
    rmse = np.sqrt(mean_squared_error(trues, preds))
    mae = mean_absolute_error(trues, preds)
    r2 = r2_score(trues, preds)
    return rmse, mae, r2


train_rmse, train_mae, train_r2 = evaluate_on_loader(train_loader)
val_rmse, val_mae, val_r2 = evaluate_on_loader(val_loader)

print("\n" + "=" * 50)
print("📊 Final Model Performance")
print("=" * 50)
print(f"Train Set (≤2018):  RMSE={train_rmse:.4f}, MAE={train_mae:.4f}, R²={train_r2:.4f}")
print(f"Val   Set (2019-2020):  RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, R²={val_r2:.4f}")
print("=" * 50)

# 观测值 vs 预测值散点图
model.eval()
preds, trues = [], []
for data in val_loader:
    data = data.to(device)
    out = model(data)
    y = data.y.view(-1, n_data_nodes)
    preds.append(out.cpu().detach())
    trues.append(y.cpu().detach())
preds = torch.cat(preds, dim=0).numpy().flatten()
trues = torch.cat(trues, dim=0).numpy().flatten()

plt.figure(figsize=(6, 6))
sns.scatterplot(x=trues, y=preds, alpha=0.6, s=20)
plt.plot([trues.min(), trues.max()], [trues.min(), trues.max()], 'r--', lw=2)
rmse = np.sqrt(mean_squared_error(trues, preds))
mae = mean_absolute_error(trues, preds)
r2 = r2_score(trues, preds)
plt.text(0.05, 0.9, f'R² = {r2:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}',
         transform=plt.gca().transAxes, fontsize=12)
plt.xlabel('Observed Temperature (°C)')
plt.ylabel('Predicted Temperature (°C)')
plt.tight_layout()
plt.savefig("obs_vs_pred.png", dpi=300, bbox_inches='tight')
plt.show()

# 残差分析
residuals = trues - preds
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.scatter(preds, residuals, alpha=0.6)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Predicted')
plt.ylabel('Residuals')
plt.title('Residuals vs Fitted')

plt.subplot(1, 2, 2)
sns.histplot(residuals, kde=True, bins=30)
plt.xlabel('Residuals')
plt.title('Residual Distribution')
plt.tight_layout()
plt.savefig("residuals_analysis.png", dpi=300, bbox_inches='tight')
plt.show()

# 时间序列图
val_df = df[(df['year'].isin([2019, 2020])) & (df['province'].isin(common_provinces))].copy()
val_df = val_df.sort_values(['year', 'month']).reset_index(drop=True)
val_df['pred_temp'] = preds

monthly_avg = val_df.groupby(['year', 'month'])[['temperature_2m', 'pred_temp']].mean().reset_index()
monthly_avg['date'] = pd.to_datetime(monthly_avg[['year', 'month']].assign(day=1))

plt.figure(figsize=(12, 5))
plt.plot(monthly_avg['date'], monthly_avg['temperature_2m'], 'o-', label='Observed', markersize=4)
plt.plot(monthly_avg['date'], monthly_avg['pred_temp'], 's--', label='Predicted', markersize=4)
plt.xlabel('Time')
plt.ylabel('Air temperature (°C)')
plt.legend()
plt.tight_layout()
plt.savefig("national_temp_timeseries.png", dpi=300, bbox_inches='tight')
plt.show()


# 季节误差热力图
def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Autumn'


val_df['season'] = val_df['month'].apply(get_season)
val_df['abs_error'] = np.abs(val_df['temperature_2m'] - val_df['pred_temp'])

seasonal_error = val_df.groupby(['province', 'season'])['abs_error'].mean().unstack(fill_value=0)
plt.figure(figsize=(10, 8))
sns.heatmap(seasonal_error.loc[data_provinces], annot=True, fmt=".2f", cmap="YlOrRd")
plt.xlabel('Season')
plt.ylabel('Province')
plt.tight_layout()
plt.savefig("seasonal_error_heatmap.png", dpi=300, bbox_inches='tight')
plt.show()

# -----------------------------
# 12. 🔧 空间误差热力图（使用修改版 plot_china_base）
# -----------------------------
province_mae = val_df.groupby('province')['abs_error'].mean().reset_index()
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

# 🔧 调用修改版绘图函数（九段线直接绘制在主图）
plot_china_base(ax, gdf_valid, gdf_nine_dash, title='Spatial MAE Distribution')
plt.tight_layout()
plt.savefig("spatial_mae_map_standard.png", dpi=300, bbox_inches='tight')
plt.show()

# -----------------------------
# 13. LISA空间自相关分析（同样使用修改版绘图函数）
# -----------------------------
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

gdf_lisa = gdf_valid.merge(province_mae, on='province_en', how='left')
gdf_lisa_data = gdf_lisa[gdf_lisa['province_en'].isin(common_provinces)].copy()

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


plot_china_base(ax, gdf_valid, gdf_nine_dash, title='LISA Clusters of MAE')
plt.tight_layout()
plt.savefig("lisa_mae_clusters_standard.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n📊 LISA聚类结果统计:")
print(gdf_lisa_data['lisa_cluster'].value_counts())

# -----------------------------
# 14. 排列特征重要性
# -----------------------------
print("\n🔍 Computing Permutation Feature Importance...")

val_x_list, val_y_list = [], []
for data in val_loader:
    val_x_list.append(data.x.cpu().numpy())
    val_y_list.append(data.y.cpu().numpy())
val_x_all = np.vstack(val_x_list)
val_y_all = np.hstack(val_y_list)

with torch.no_grad():
    model.eval()
    preds_original = []
    for data in val_loader:
        data = data.to(device)
        out = model(data)
        preds_original.append(out.cpu().numpy())
    preds_original = np.concatenate(preds_original, axis=0).flatten()
baseline_mae = mean_absolute_error(val_y_all, preds_original)
print(f"Baseline MAE: {baseline_mae:.4f}")

importances = []
for i, feat in enumerate(feature_cols):
    print(f"  Permuting feature {i + 1}/{len(feature_cols)}: {feat}")
    mae_scores = []
    for _ in range(3):
        x_perm = val_x_all.copy()
        np.random.shuffle(x_perm[:, i])
        perm_preds = []
        start = 0
        for original_data in val_loader:
            n_batch = original_data.x.shape[0]
            x_batch = torch.tensor(x_perm[start:start + n_batch], dtype=torch.float).to(device)
            edge_index = original_data.edge_index.to(device)
            temp_data = Data(x=x_batch, edge_index=edge_index)
            with torch.no_grad():
                out = model(temp_data)
            perm_preds.append(out.cpu().numpy())
            start += n_batch
        perm_preds = np.concatenate(perm_preds, axis=0).flatten()
        mae = mean_absolute_error(val_y_all, perm_preds)
        mae_scores.append(mae)
    importances.append(np.mean(mae_scores) - baseline_mae)

importances = np.array(importances)
plt.figure(figsize=(10, 6))
indices = np.argsort(importances)[::-1]
plt.barh(range(len(feature_cols)), importances[indices])
plt.yticks(range(len(feature_cols)), [feature_cols[i] for i in indices])
plt.xlabel('Increase in MAE (Permutation Importance)')
plt.title('Global Feature Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance_permutation.png", dpi=300, bbox_inches='tight')
plt.show()