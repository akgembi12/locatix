import pandas as pd
import geopandas as gpd
import folium
import json
import numpy as np
import osmnx as ox
from shapely.geometry import Polygon, box

# ==========================================
# 1. VERİ YÜKLEME VE HAZIRLIK
# ==========================================
print("📂 Veriler yükleniyor...")
try:
    df_shops = pd.read_csv("veriler_hazir.csv")
    with open('adsiz.txt', 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)
except FileNotFoundError:
    print("❌ HATA: 'veriler_hazir.csv' veya 'adsiz.txt' bulunamadı!")
    exit()

poly_coords = geojson_data['geometry']['coordinates'][0]
mahalle_poly = Polygon(poly_coords)
gdf_mahalle = gpd.GeoDataFrame(index=[0], crs='EPSG:4326', geometry=[mahalle_poly])

gdf_shops = gpd.GeoDataFrame(
    df_shops, geometry=gpd.points_from_xy(df_shops.lon, df_shops.lat), crs="EPSG:4326"
)

# ==========================================
# 2. OSM HİBRİT VERİ ÇEKİMİ (BİNA + YOL)
# ==========================================
print("🌐 OSM verileri analiz ediliyor (Hassas Mod)...")
try:
    # 1. Ana Yollar (Bonus için: primary, secondary, tertiary)
    roads = ox.features_from_polygon(mahalle_poly, tags={"highway": ["primary", "secondary", "tertiary"]})
    road_buffer = roads.to_crs(epsg=32635).buffer(30).unary_union
    road_buffer_4326 = gpd.GeoSeries([road_buffer], crs="EPSG:32635").to_crs(epsg=4326).iloc[0]
    
    # 2. Tüm Yollar (Canlılık kanıtı için - Bina olmayan yerlerde sokak var mı?)
    all_streets = ox.features_from_polygon(mahalle_poly, tags={"highway": True})
    street_buffer = all_streets.to_crs(epsg=32635).buffer(15).unary_union
    street_buffer_4326 = gpd.GeoSeries([street_buffer], crs="EPSG:32635").to_crs(epsg=4326).iloc[0]

    # 3. Binalar (Mevcutsa tam puan)
    buildings = ox.features_from_polygon(mahalle_poly, tags={"building": True})
    buildings_union = buildings.unary_union
except Exception as e:
    print(f"⚠️ OSM uyarısı: {e}. Bazı filtreler kısıtlı çalışabilir.")
    road_buffer_4326 = street_buffer_4326 = buildings_union = None

# ==========================================
# 3. SEKTÖREL HİYERARŞİ
# ==========================================
category_map = {
    'Restoran': '1a', 'Pizzacılar': '1a', 'Fast food': '1a', 'Suşi restoranı': '1a',
    'Hazır yemek teslim servisleri': '1b', 'Catering Firmaları': '1b',
    'Kahve dükkanı': '1c', 'Kafe': '1c', 'Kahve dükkanları': '1c', 'Pasta, şekerleme ve tatlı': '1c',
    'Market': '2a', 'Bakkal': '2a', 'Diğer': '2a',
    'Kasap, şarküteri': '2b', 'Manavlar': '2b', 'Süt ürünleri satış mağazaları': '2b', 
    'Gıda pazarı': '2b', 'Pazarlar ve çarşılar': '2b', 'Gıda Üreticileri': '2c',
    'Berberler': '3a', 'Kuaförler': '3a', 'Güzellik salonu': '3b', 'Manikür-pedikür': '3b',
    'Giyim mağazası': '4a', 'Toptan giyim': '4a', 'Büyük mağazalar': '4a', 'Cami': '5a'
}

def get_comp_puan(target, competitor):
    t_sub, c_sub = category_map.get(target, 'u'), category_map.get(competitor, 'u')
    if '5a' in [t_sub, c_sub] or 'u' in [t_sub, c_sub]: return 0.0
    if target == competitor: return 1.0
    if t_sub[0] == c_sub[0]: # Aynı ana grup
        if t_sub == c_sub: return 0.85
        pair = {t_sub, c_sub}
        if t_sub[0] == '1': return 0.25 if pair == {'1a','1b'} else 0.20 if pair == {'1b','1c'} else 0.15
        if t_sub[0] == '2': return 0.65 if pair == {'2a','2b'} else 0.20
        if t_sub[0] == '3': return 0.35
    return 0.05

# ==========================================
# 4. GRID SİSTEMİ VE HİBRİT ANALİZ (50m)
# ==========================================
print("📐 50m Izgara sistemi ve hibrit canlılık hesaplanıyor...")
gdf_mahalle_utm = gdf_mahalle.to_crs(epsg=32635)
xmin, ymin, xmax, ymax = gdf_mahalle_utm.total_bounds
grid_size = 50 

grid_cells = [box(x, y, x + grid_size, y + grid_size) for x in np.arange(xmin, xmax, grid_size) for y in np.arange(ymin, ymax, grid_size)]
gdf_grid = gpd.GeoDataFrame(geometry=grid_cells, crs='EPSG:32635').to_crs(epsg=4326)
gdf_grid = gdf_grid[gdf_grid.intersects(mahalle_poly)].reset_index(drop=True)
gdf_grid['grid_id'] = gdf_grid.index

# Dükkanları gridlere ata
joined = gpd.sjoin(gdf_shops, gdf_grid, how="inner", predicate="within")

def calculate_grid_features(row):
    # Yol Bonusu (+20)
    bonus = 20 if road_buffer_4326 and row.geometry.intersects(road_buffer_4326) else 0
    
    # Hibrit Canlılık Katsayısı
    has_bldg = buildings_union and row.geometry.intersects(buildings_union)
    has_shop = row.grid_id in joined['index_right'].values
    has_street = street_buffer_4326 and row.geometry.intersects(street_buffer_4326)
    
    if has_bldg: v = 1.0     # Bina varsa tam güven
    elif has_shop: v = 0.9   # Dükkan varsa kesin yerleşim
    elif has_street: v = 0.75 # Bina yok ama sokak varsa (Resimdeki sağ taraf çözümü)
    else: v = 0.1            # Hiçbiri yoksa boş arazi
    
    return pd.Series([bonus, v])

gdf_grid[['road_bonus', 'vitality']] = gdf_grid.apply(calculate_grid_features, axis=1)
gdf_grid['neighbors'] = gdf_grid.apply(lambda r: gdf_grid[gdf_grid.touches(r.geometry)].grid_id.tolist(), axis=1)

# ==========================================
# 5. SKORLAMA VE ANALİZ
# ==========================================
categories = sorted([c for c in df_shops['Category'].unique() if category_map.get(c) not in ['5a', 'u']])
all_scores = {}
grid_shop_data = {int(i): joined[joined['index_right'] == i][['Title', 'Category']].to_dict('records') for i in gdf_grid.index}

for cat in categories:
    scores = []
    for idx, row in gdf_grid.iterrows():
        p = sum([get_comp_puan(cat, s) for s in joined[joined['index_right'] == row.grid_id]['Category']]) * 1.0
        p += sum([get_comp_puan(cat, s) for s in joined[joined['index_right'].isin(row.neighbors)]['Category']]) * 0.4
        
        # Denklem: (100 - Ceza + Yol Bonusu) * Canlılık Çarpanı
        s = (100 - (p * 35) + row.road_bonus) * row.vitality
        scores.append(max(1, min(100, int(s))))
    all_scores[cat] = scores

# ==========================================
# 6. HARİTA VE SIDEBAR (HTML/JS)
# ==========================================
m = folium.Map(location=[41.096, 29.034], zoom_start=16, tiles="cartodbpositron")
scores_json, shops_json, bonus_json = json.dumps(all_scores), json.dumps(grid_shop_data), json.dumps(gdf_grid['road_bonus'].to_dict())

sidebar_html = f"""
<div id="sidebar" style="position: fixed; top: 20px; left: 20px; width: 320px; background: white; z-index:9999; padding: 20px; border-radius: 15px; font-family: sans-serif; box-shadow: 0 10px 30px rgba(0,0,0,0.2);">
    <h2 style="margin:0; color:#2c3e50;">Locatix AI</h2>
    <p style="font-size:11px; color:#7f8c8d; margin-bottom:15px;">50m Hassasiyet & Hibrit Canlılık Filtresi</p>
    <select id="cat_select" style="width:100%; padding:10px; border-radius:8px; border:1px solid #ddd;" onchange="updateMap()">
        <option value="">Sektör Seçiniz...</option>
        {" ".join([f'<option value="{c}">{c}</option>' for c in categories])}
    </select>
    <div style="margin-top:15px; background: linear-gradient(to right, #d73027, #fee08b, #1a9850); height:8px; border-radius:4px;"></div>
    <div style="display:flex; justify-content:space-between; font-size:10px; margin-top:5px; font-weight:bold;">
        <span>DÜŞÜK</span><span>ORTA</span><span>YÜKSEK</span>
    </div>
</div>
<script>
    var allScores = {scores_json}, gridShops = {shops_json}, bonuses = {bonus_json}, catMap = {json.dumps(category_map)};
    function getComp(t, c) {{
        if(t==c) return 1.0; 
        let tS = catMap[t], cS = catMap[c]; if(!tS || !cS || tS=='5a' || cS=='5a') return 0;
        if(tS[0]==cS[0]) {{
            if(tS[0]=='1') {{ let p=[tS,cS].sort().join(""); return p=="1a1b"?0.25:p=="1b1c"?0.20:0.15; }}
            if(tS[0]=='2') return ([tS,cS].sort().join("")=="2a2b"?0.65:0.20);
            return 0.35;
        }}
        return 0.05;
    }}
    function updateMap() {{
        var sel = document.getElementById("cat_select").value; if(!sel) return;
        {m.get_name()}.eachLayer(l => {{
            if(l.feature && l.feature.properties.grid_id !== undefined) {{
                let gid = l.feature.properties.grid_id, s = allScores[sel][gid], b = bonuses[gid];
                l.setStyle({{fillColor: s>80?'#1a9850':s>60?'#91cf60':s>40?'#fee08b':s>20?'#fc8d59':'#d73027', fillOpacity: 0.7}});
                let h = "<b>Uygunluk: %"+s+"</b>"+(b>0?"<br><span style='color:green'>★ Yol Bonusu: +"+b+"</span>":"")+"<hr><ul>";
                (gridShops[gid]||[]).forEach(sh => h+="<li>"+sh.Title+"<br><small>"+sh.Category+" (%"+(getComp(sel,sh.Category)*100).toFixed(0)+" rekabet)</small></li>");
                l.bindPopup(h+(gridShops[gid].length==0?"<li>Rakip yok.</li>":"")+"</ul>");
            }}
        }});
    }}
</script>
"""
folium.GeoJson(gdf_grid, style_function=lambda x: {'color':'gray','weight':0.2,'fillOpacity':0.1}).add_to(m)
m.get_root().html.add_child(folium.Element(sidebar_html))
m.save("Locatix_Final_V4.html")
print("✅ BAŞARILI: 'Locatix_Final_V4.html' oluşturuldu.")
