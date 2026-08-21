export type PredictionRequest = {
  location: string; carpet_area_sqft: number; floor_num: number; bathroom: number; balcony: number;
  furnishing: string; transaction: string; ownership: string; facing: string;
};
export type PredictionResponse = { predicted_price: number };
