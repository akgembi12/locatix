import pandas as pd
from geopy.geocoders import ArcGIS
from geopy.extra.rate_limiter import RateLimiter
import time

# 1. Veriyi Oku
print("CSV dosyası okunuyor...")
df = pd.read_csv("Başlıksız form.csv", header=None)

# Sütunları belirle (0: İsim, 7: Kategori, 9: Adres)
df_shops = df[[0, 7, 9]].copy()
df_shops.columns = ['Title', 'Category', 'Address']
df_shops['Category'] = df_shops['Category'].fillna("Diğer")

# 2. Geocoder Ayarları
geolocator = ArcGIS(user_agent="fsm_hazirlik")
# Saniyede en fazla 2-3 sorgu göndererek engellenmeyi önlüyoruz
geocode = RateLimiter(geolocator.geocode, min_delay_seconds=0.5)

def get_coords(addr):
    try:
        print(f"Çözümleniyor: {addr[:30]}...")
        loc = geolocator.geocode(addr)
        if loc:
            return loc.latitude, loc.longitude
    except Exception as e:
        print(f"Hata oluştu: {e}")
        return None, None
    return None, None

# 3. İşlemi Başlat
print("Adresler koordinata dönüştürülüyor (Bu işlem zaman alabilir)...")
df_shops['coords'] = df_shops['Address'].apply(get_coords)

# Koordinatları ayrı sütunlara ayır
df_shops[['lat', 'lon']] = pd.DataFrame(df_shops['coords'].tolist(), index=df_shops.index)

# Koordinatı bulunamayanları temizle (isteğe bağlı)
df_shops = df_shops.dropna(subset=['lat', 'lon'])

# 4. Kaydet
df_shops.to_csv("veriler_hazir.csv", index=False, encoding='utf-8-sig')
print("\nİşlem tamam! 'veriler_hazir.csv' dosyası oluşturuldu.")
