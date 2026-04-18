import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from entsoe import EntsoePandasClient
import os

with open("data/api_key.txt", "r") as f:
    api_key = f.read().strip()
country = "FR"

def get_vwap(df_subset, col_name):
        return (df_subset.groupby("deliverystart")
                .agg(pv_sum=("PV", "sum"), vol_sum=("volume", "sum"))
                .assign(**{col_name: lambda x: x["pv_sum"] / x["vol_sum"]})
                [[col_name]])

def id3_process(data: pd.DataFrame, output_file: str) -> None:
    if os.path.exists(output_file):
         return None
    
    data["PV"] = data["price"] * data["volume"]
    diff = data["deliverystart"] - data["executiontime"]
    
    # Logic for ID3: Trades within 3 hours of delivery
    data["select1"] = diff < pd.Timedelta(hours=3)
    
    # Logic for VWA_T0: Trades between 3h and 3h 15m before delivery
    # Note: Python's chained comparison works beautifully here
    data["select2"] = (pd.Timedelta(hours=3, minutes=15) >= diff) & (diff >= pd.Timedelta(hours=3))

    # 4. Calculate both metrics
    res_id3 = get_vwap(data[data["select1"]], "id3")
    res_t0 = get_vwap(data[data["select2"]], "vwa_t0")

    # 5. Join them together
    # join='outer' ensures we keep the row even if one metric is missing for a time slot
    final_res = res_id3.join(res_t0, how='outer').reset_index()

    # 6. Save to CSV
    final_res.to_csv(output_file, index=False)

    return None

def VWA_process_10(data : pd.DataFrame, output_file : str) -> None:
    if os.path.exists(output_file):
         return None
    
    # 1. Prepare PV and Time Difference
    data["PV"] = data["price"] * data["volume"]
    diff = data["deliverystart"] - data["executiontime"]
    
    # 2. Build the deltas: [175, 165, 150, ..., 30]
    # Starting at 175 (Serafin et al. 2022)
    deltas = [175, 165]
    for _ in range(9):
        deltas.append(deltas[-1] - 15)
        
    res = []
    
    data["select_t0"] = (pd.Timedelta(hours=3, minutes=15) >= diff) & (diff >= pd.Timedelta(hours=3))

    # 4. Calculate both metrics
    res_t0 = get_vwap(data[data["select_t0"]], "vwa_t0")
    res.append(res_t0)

    # 3. Iterate through the windows
    for i in range(len(deltas) - 1):
        # Define the window boundaries
        upper = pd.Timedelta(minutes=deltas[i])
        lower = pd.Timedelta(minutes=deltas[i+1])
        
        # Select data within this specific 15-minute slice
        mask = (diff < upper) & (diff >= lower)
        
        # Calculate VWAP using your existing function
        # Each call returns a DF indexed by 'deliverystart'
        df_slice = get_vwap(data[mask], f"vwa_t{i+1}")
        res.append(df_slice)
    
    # 4. Combine all slices side-by-side
    # axis=1 aligns them on the 'deliverystart' index
    final_res = pd.concat(res, axis=1, join='outer').sort_index().reset_index()

    # 5. Save results
    final_res.to_csv(output_file, index=False)

    return None

def VWA_process_4(data : pd.DataFrame, output_file : str) -> None:
    if os.path.exists(output_file):
         return None
    
    # 1. Prepare PV and Time Difference
    data["PV"] = data["price"] * data["volume"]
    diff = data["deliverystart"] - data["executiontime"]
    
    # 2. Build the deltas: [175, 165, 150, ..., 30]
    # Starting at 175 (Serafin et al. 2022)
    deltas = [175, 150,120,90,60]
        
    res = []
    
    data["select_t0"] = (pd.Timedelta(hours=3, minutes=15) >= diff) & (diff >= pd.Timedelta(hours=3))

    # 4. Calculate both metrics
    res_t0 = get_vwap(data[data["select_t0"]], "vwa_t0")
    res.append(res_t0)

    # 3. Iterate through the windows
    for i in range(len(deltas) - 1):
        # Define the window boundaries
        upper = pd.Timedelta(minutes=deltas[i])
        lower = pd.Timedelta(minutes=deltas[i+1])
        
        # Select data within this specific 15-minute slice
        mask = (diff < upper) & (diff >= lower)
        
        # Calculate VWAP using your existing function
        # Each call returns a DF indexed by 'deliverystart'
        df_slice = get_vwap(data[mask], f"vwa_t{i+1}")
        res.append(df_slice)
    
    # 4. Combine all slices side-by-side
    # axis=1 aligns them on the 'deliverystart' index
    final_res = pd.concat(res, axis=1, join='outer').sort_index().reset_index()

    # 5. Save results
    final_res.to_csv(output_file, index=False)

    return None

def download(source : str,country : str) ->None:
    data = pd.read_csv(source + "/id3.csv")
    data["deliverystart"] = pd.to_datetime(data["deliverystart"], errors='coerce', format='ISO8601')
    first_ts = df["deliverystart"].min()
    last_ts = df["deliverystart"].max()
    start_day = first_ts.strftime("%Y%m%d")
    end_day = last_ts.strftime("%Y%m%d")
    
    client = EntsoePandasClient(api_key=api_key)
    start = pd.Timestamp(start_day, tz='UTC')
    end = pd.Timestamp(end_day, tz='UTC')
    country_code = country



    if not os.path.exists(source + "da.csv"):
         da = client.query_day_ahead_prices(country_code, start, end)
         da.index = da.index.tz_convert('UTC').tz_localize(None)
         da = da.to_frame(name="da")
         da.to_csv(source + "/da.csv")
    
    if not os.path.exists(source + "/external.csv"):
         load_realized = client.query_load(country_code, start= start , end = end)
         load_realized.index = load_realized.index.tz_convert('UTC').tz_localize(None)
         load_forecast = client.query_load_forecast(country_code, start= start, end = end)
         load_forecast.index = load_forecast.index.tz_convert('UTC').tz_localize(None)
         loads = load_realized.join(load_forecast, how='outer')
         loads.columns = ["load_realized","load_forecast"]

         prod_forecasts = client.query_wind_and_solar_forecast(country_code, start = start, end = end, psr_type=None)
         prod_forecasts["wind_forecast"] = prod_forecasts[['Wind Offshore', 'Wind Onshore']].sum(axis=1, min_count=1)
         prod_forecasts = prod_forecasts[["Solar","wind_forecast"]]
         prod_forecasts.columns =["solar_forecast","wind_forecast"]
         prod_forecasts.index = prod_forecasts.index.tz_convert('UTC').tz_localize(None)

         prod_realized = client.query_generation(country_code, start = start, end = end, psr_type=None)
         prod_realized = prod_realized[[("Solar","Actual Aggregated"),("Wind Offshore","Actual Aggregated"),("Wind Onshore","Actual Aggregated")]]
         prod_realized.columns = ["solar_realized","windoff_realized","windon_realized"]
         prod_realized["wind_realized"] = prod_realized[['windoff_realized', 'windon_realized']].sum(axis=1, min_count=1)
         prod_realized = prod_realized[["solar_realized","wind_realized"]]
         prod_realized.columns =["solar_realized","wind_realized"]
         prod_realized.index = prod_realized.index.tz_convert('UTC').tz_localize(None)

         external_df = loads.join([prod_forecasts, prod_realized], how='outer')
         for truc in ["load","solar","wind"]:
              external_df[f"{truc}_error"] = external_df[f"{truc}_realized"] - external_df[f"{truc}_forecast"]
         external_df[(external_df.index.minute == 0)].to_csv(source + "/external.csv")
    
    return None

def process(source : str, outputsources:str,output_file: str) -> None:
    id3 = pd.read_csv(os.path.join(source, "id3.csv"), index_col=0, parse_dates=True)
    da = pd.read_csv(os.path.join(source, "da.csv"), index_col=0, parse_dates=True)
    external = pd.read_csv(os.path.join(source, "external.csv"), index_col=0, parse_dates=True)
    full_df = id3.join([da, external], how='outer')
    select_var = ["id3","da","spread","vwa_t0","solar_forecast","wind_forecast","load_forecast"]


    full_df['spread'] = full_df['id3']- full_df['da']
    for i in range(4,25):
         full_df[f"id3_lag{i}"] = full_df['id3'].shift(i)
         select_var.append(f"id3_lag{i}")
    for i in range(24):
         full_df[f"da_lag{i+1}"] = full_df['da'].shift(i+1)
         select_var.append(f"da_lag{i+1}")
         full_df[f"solar_forecast_lag{i+1}"] = full_df[f"solar_forecast"].shift(i+1)
         select_var.append(f"solar_forecast_lag{i+1}")
         full_df[f"wind_forecast_lag{i+1}"] = full_df[f"wind_forecast"].shift(i+1)
         select_var.append(f"wind_forecast_lag{i+1}")
         full_df[f"load_forecast_lag{i+1}"] = full_df[f"load_forecast"].shift(i+1)
         select_var.append(f"load_forecast_lag{i+1}")
    for i in [4,24]:
         full_df[f"solar_realized_lag{i}"] = full_df[f"solar_realized"].shift(i)
         select_var.append(f"solar_realized_lag{i}")
         full_df[f"wind_realized_lag{i}"] = full_df[f"wind_realized"].shift(i)
         select_var.append(f"wind_realized_lag{i}")
         full_df[f"load_realized_lag{i}"] = full_df[f"load_realized"].shift(i)
         select_var.append(f"load_realized_lag{i}")
    
    full_df["sin_hour"] = np.sin(2 * np.pi * full_df.index.hour / 24)
    full_df["cos_hour"] = np.cos(2 * np.pi * full_df.index.hour / 24)
    full_df["sin_dayofyear"] = np.sin(2 * np.pi * full_df.index.dayofyear / 365)
    full_df["cos_dayofyear"] = np.cos(2 * np.pi * full_df.index.dayofyear / 365)
    select_var += ["sin_hour", "cos_hour","sin_dayofyear", "cos_dayofyear"]

    full_df.to_csv(source + "/all_externals.csv")
    full_df[select_var].to_csv(outputsources + "/"+output_file)
    
    return None

if __name__ == "__main__":
    # 1. Define your folders
    repertoires = ['./data/raw/IJ_2023','./data/raw/IJ_2024', './data/raw/IJ_2025']

    # 2. Find all CSV files in those folders
    all_files = []
    for rep in repertoires:
        # This looks for any file ending in .csv within the specified folders
        files = [os.path.join(rep, f) for f in os.listdir(rep)
                 if f.endswith(".csv")]
        all_files.extend(files)

    # 3. Read and combine
    # Using a list comprehension to read each file and pd.concat to join them
    df = pd.concat((pd.read_csv(f,sep=";") for f in all_files), ignore_index=True)
    df["executiontime"] = pd.to_datetime(
        df["executiontime"],
        errors="coerce",
        format="ISO8601").dt.floor("s")
    df["deliverystart"] = pd.to_datetime(
        df["deliverystart"],
        errors="coerce",
        format="ISO8601").dt.floor("s")
    df = df[df['product'] == "xbid_hour_power"]

    # 4. Calcule les id3 et VWA t0 (Serafin et al. 2022) et les stockent dans un csv
    id3_process(df, "data/raw/id3.csv")

    # 5. calcule les VWA  t1 -> t10 (Serafin et al. 2022) et les stockent dans un csv
    VWA_process_10(df,"data/processed/vwa_10.csv" )

    VWA_process_4(df,"data/processed/vwa_4.csv" )

    # 6. S'il n'y a pas les données, télécharge les prix da, forecast  wind solar et load, ainsi que vrai valeur.
    download("data/raw",country=country)

    # 7. merge les dataframes id3, da rajoute les bon lags, forecast wind solar load, realized wind solar load avec bon lags 
    process("data/raw","data/processed","final_features1.csv")
