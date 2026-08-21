import pandas as pd

FEATURE_COLUMNS = [
    'carpet_area_sqft', 'floor_num', 'bathroom', 'balcony',
    'location_grouped', 'Furnishing', 'Transaction', 'Ownership', 'facing'
]


def request_to_frame(request):
    return pd.DataFrame([{
        'carpet_area_sqft': request.carpet_area_sqft,
        'floor_num': request.floor_num,
        'bathroom': request.bathroom,
        'balcony': request.balcony,
        'location_grouped': request.location.strip().lower(),
        'Furnishing': request.furnishing,
        'Transaction': request.transaction,
        'Ownership': request.ownership,
        'facing': request.facing,
    }], columns=FEATURE_COLUMNS)
