"""
Synthetic Indian Housing Dataset Generator
==========================================
This script generates a SYNTHETIC dataset modeled on real Indian housing market
patterns for cities like Chennai, Bangalore, Mumbai, Delhi, Hyderabad, and Pune.

IMPORTANT: This is NOT real-world data. It is generated for educational and
demonstration purposes only. The price ranges, distributions, and feature
relationships are designed to approximate real Indian market trends but do
not represent actual transactions.

The dataset is used to demonstrate the full ML pipeline in a college project.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 1000  # Number of records

# --- City and Location Setup ---
cities = {
    'Chennai': {
        'locations': ['Adyar', 'T Nagar', 'Anna Nagar', 'Velachery', 'Tambaram',
                       'OMR', 'ECR', 'Porur', 'Guindy', 'Mylapore'],
        'base_price_per_sqft': 7500,
        'premium_locations': ['Adyar', 'T Nagar', 'ECR', 'Mylapore']
    },
    'Bangalore': {
        'locations': ['Whitefield', 'Koramangala', 'HSR Layout', 'Electronic City',
                       'Jayanagar', 'Indiranagar', 'Marathahalli', 'Hebbal',
                       'Yelahanka', 'Banashankari'],
        'base_price_per_sqft': 8000,
        'premium_locations': ['Koramangala', 'Indiranagar', 'Jayanagar', 'HSR Layout']
    },
    'Mumbai': {
        'locations': ['Andheri', 'Bandra', 'Powai', 'Thane', 'Navi Mumbai',
                       'Borivali', 'Malad', 'Goregaon', 'Dadar', 'Worli'],
        'base_price_per_sqft': 15000,
        'premium_locations': ['Bandra', 'Worli', 'Powai', 'Dadar']
    },
    'Delhi': {
        'locations': ['Dwarka', 'Rohini', 'Saket', 'Vasant Kunj', 'Janakpuri',
                       'Lajpat Nagar', 'Greater Kailash', 'Pitampura',
                       'Mayur Vihar', 'Punjabi Bagh'],
        'base_price_per_sqft': 10000,
        'premium_locations': ['Greater Kailash', 'Vasant Kunj', 'Saket', 'Punjabi Bagh']
    },
    'Hyderabad': {
        'locations': ['Gachibowli', 'HITEC City', 'Banjara Hills', 'Jubilee Hills',
                       'Kukatpally', 'Madhapur', 'Kondapur', 'Begumpet',
                       'Secunderabad', 'LB Nagar'],
        'base_price_per_sqft': 6500,
        'premium_locations': ['Banjara Hills', 'Jubilee Hills', 'Gachibowli', 'Madhapur']
    },
    'Pune': {
        'locations': ['Hinjewadi', 'Kothrud', 'Baner', 'Wakad', 'Viman Nagar',
                       'Hadapsar', 'Kharadi', 'Aundh', 'Pimpri', 'Magarpatta'],
        'base_price_per_sqft': 7000,
        'premium_locations': ['Kothrud', 'Baner', 'Aundh', 'Viman Nagar']
    }
}

property_types = ['Apartment', 'Independent House', 'Villa', 'Builder Floor']
furnishing_options = ['Unfurnished', 'Semi-Furnished', 'Fully Furnished']
parking_options = [0, 1, 2, 3]

# --- Generate Records ---
records = []

for i in range(N):
    # Pick a city (weighted towards Chennai and Bangalore for Indian context)
    city = np.random.choice(
        list(cities.keys()),
        p=[0.25, 0.25, 0.15, 0.15, 0.10, 0.10]
    )
    city_info = cities[city]

    # Pick a location within that city
    location = np.random.choice(city_info['locations'])
    is_premium = location in city_info['premium_locations']

    # Property type
    prop_type = np.random.choice(
        property_types,
        p=[0.45, 0.25, 0.15, 0.15]
    )

    # Area in square feet (varies by property type)
    if prop_type == 'Apartment':
        area = int(np.random.normal(1200, 400))
        area = max(500, min(area, 3000))
    elif prop_type == 'Independent House':
        area = int(np.random.normal(1800, 500))
        area = max(800, min(area, 4000))
    elif prop_type == 'Villa':
        area = int(np.random.normal(2500, 700))
        area = max(1500, min(area, 5000))
    else:  # Builder Floor
        area = int(np.random.normal(1400, 350))
        area = max(600, min(area, 2800))

    # Bedrooms (correlated with area)
    if area < 800:
        bedrooms = np.random.choice([1, 2], p=[0.7, 0.3])
    elif area < 1200:
        bedrooms = np.random.choice([1, 2, 3], p=[0.2, 0.6, 0.2])
    elif area < 1800:
        bedrooms = np.random.choice([2, 3, 4], p=[0.3, 0.5, 0.2])
    elif area < 2500:
        bedrooms = np.random.choice([3, 4, 5], p=[0.3, 0.5, 0.2])
    else:
        bedrooms = np.random.choice([4, 5, 6], p=[0.3, 0.5, 0.2])

    # Bathrooms (correlated with bedrooms)
    bathrooms = max(1, bedrooms - np.random.choice([0, 1], p=[0.6, 0.4]))

    # Floors
    if prop_type == 'Apartment':
        floors = 1
    elif prop_type == 'Villa':
        floors = np.random.choice([2, 3], p=[0.6, 0.4])
    else:
        floors = np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])

    # Property age (years)
    age = max(0, int(np.random.exponential(10)))
    age = min(age, 50)

    # Parking spots
    if prop_type in ['Villa', 'Independent House']:
        parking = np.random.choice([1, 2, 3], p=[0.3, 0.5, 0.2])
    else:
        parking = np.random.choice(parking_options, p=[0.15, 0.50, 0.30, 0.05])

    # Furnishing
    furnishing = np.random.choice(
        furnishing_options,
        p=[0.35, 0.40, 0.25]
    )

    # --- Price Calculation (with realistic factors) ---
    base_price = city_info['base_price_per_sqft']

    # Premium location multiplier
    location_mult = 1.3 if is_premium else np.random.uniform(0.85, 1.1)

    # Property type multiplier
    type_mult = {
        'Apartment': 1.0,
        'Independent House': 1.15,
        'Villa': 1.4,
        'Builder Floor': 0.95
    }[prop_type]

    # Age depreciation (newer = more expensive)
    age_factor = max(0.6, 1.0 - (age * 0.008))

    # Furnishing premium
    furn_mult = {
        'Unfurnished': 1.0,
        'Semi-Furnished': 1.08,
        'Fully Furnished': 1.18
    }[furnishing]

    # Parking premium
    parking_premium = parking * 200000

    # Calculate price
    price = (base_price * area * location_mult * type_mult * age_factor * furn_mult
             + parking_premium)

    # Add realistic noise (±15%)
    noise = np.random.normal(1.0, 0.15)
    noise = max(0.7, min(noise, 1.3))
    price = price * noise

    # Round to nearest 10,000
    price = round(price / 10000) * 10000

    records.append({
        'City': city,
        'Location': location,
        'Property_Type': prop_type,
        'Area_SqFt': area,
        'Bedrooms': int(bedrooms),
        'Bathrooms': int(bathrooms),
        'Floors': int(floors),
        'Property_Age': int(age),
        'Parking': int(parking),
        'Furnishing': furnishing,
        'House_Price': int(price)
    })

df = pd.DataFrame(records)

# --- Introduce Realistic Data Quality Issues ---
# (For students to discover and handle during preprocessing)

# 1. Add some missing values (about 3-5% in select columns)
rng = np.random.default_rng(42)
missing_indices_bath = rng.choice(N, size=30, replace=False)
missing_indices_parking = rng.choice(N, size=25, replace=False)
missing_indices_furnishing = rng.choice(N, size=20, replace=False)
missing_indices_age = rng.choice(N, size=15, replace=False)

df.loc[missing_indices_bath, 'Bathrooms'] = np.nan
df.loc[missing_indices_parking, 'Parking'] = np.nan
df.loc[missing_indices_furnishing, 'Furnishing'] = np.nan
df.loc[missing_indices_age, 'Property_Age'] = np.nan

# 2. Add a few duplicate rows (about 2%)
dup_indices = rng.choice(N, size=20, replace=False)
duplicates = df.iloc[dup_indices].copy()
df = pd.concat([df, duplicates], ignore_index=True)

# 3. Add a few inconsistent values
# Some negative ages (data entry errors)
error_indices = rng.choice(len(df), size=5, replace=False)
df.loc[error_indices, 'Property_Age'] = -1 * df.loc[error_indices, 'Property_Age'].abs()

# Some zero area values (data entry errors)
zero_area_indices = rng.choice(len(df), size=3, replace=False)
df.loc[zero_area_indices, 'Area_SqFt'] = 0

# Shuffle the dataframe
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save to CSV
output_path = '/workshop/House_Price_Prediction/dataset/housing.csv'
df.to_csv(output_path, index=False)

print(f"Dataset generated: {output_path}")
print(f"Shape: {df.shape}")
print(f"\nColumn names: {list(df.columns)}")
print(f"\nFirst 5 rows:")
print(df.head().to_string())
print(f"\nBasic info:")
print(df.dtypes)
print(f"\nMissing values:")
print(df.isnull().sum())
print(f"\nPrice range: ₹{df['House_Price'].min():,.0f} to ₹{df['House_Price'].max():,.0f}")
print(f"Mean price: ₹{df['House_Price'].mean():,.0f}")
print(f"Median price: ₹{df['House_Price'].mean():,.0f}")
