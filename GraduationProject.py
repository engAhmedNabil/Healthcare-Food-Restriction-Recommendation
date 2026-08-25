from flask import Flask, request, jsonify
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.tokenize import word_tokenize
import string
import os
import sys
import io

import nltk
import joblib
import random
import numpy as np
from scipy.spatial.distance import cosine
import gensim.downloader as api

app = Flask(__name__)

class HiddenPrints:
    def __enter__(self):
        self._original_stdout = sys.stdout
        self._original_stderr = sys.stderr
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self._original_stdout
        sys.stderr = self._original_stderr

nltk_data_path = os.path.join(os.path.expanduser('~'), 'nltk_data')
with HiddenPrints():
    if not os.path.exists(os.path.join(nltk_data_path, 'corpora', 'stopwords')):
        nltk.download("stopwords", download_dir=nltk_data_path)
    if not os.path.exists(os.path.join(nltk_data_path, 'tokenizers', 'punkt')):
        nltk.download("punkt", download_dir=nltk_data_path)

df = pd.read_csv('output.csv')
df['obesity'] = df['obesity'].map({'Yes': 1, 'No': 0})
df['high_cholesterol'] = df['high_cholesterol'].map({'Yes': 1, 'No': 0})
df['high_blood_pressure'] = df['high_blood_pressure'].map({'Yes': 1, 'No': 0})
df['diabetes'] = df['diabetes'].map({'Yes': 1, 'No': 0})

def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    tokens = [word for word in tokens if word not in string.punctuation]
    return " ".join(tokens)
# Precompute processed ingredients for existing products
if 'processed_ingredients' not in df.columns:
    df['processed_ingredients'] = df['ingredients_text'].apply(preprocess_text)


forbidden_foods = {
    'obesity': ['sugar', 'high-fructose corn syrup', 'fried foods', 'processed snacks', 'sugary cereals', 'pastries', 'desserts', 'sodas', 'energy drinks', 'cakes', 'cookies', 'donuts', 'chips'],
    'high_cholesterol': ['saturated fats', 'trans fats', 'processed meats', 'high-cholesterol foods', 'fast food', 'deep-fried foods', 'full-fat dairy products', 'palm oil', 'margarine', 'shortening', 'butter', 'cream','olein oil (palm)','palm olein oil','palm olein','(palm olein)'],
    'high_blood_pressure': ['high-sodium foods', 'excessive alcohol', 'processed meats', 'sugary drinks', 'canned soups', 'packaged snacks', 'pickles', 'soy sauce', 'ketchup', 'sauerkraut', 'pizza', 'hot dogs'],
    'diabetes': ['high-sugar foods', 'refined carbohydrates', 'sugary beverages', 'processed sweets', 'white bread', 'white rice', 'sugary breakfast cereals', 'fruit juices', 'honey', 'candy', 'ice cream', 'pies', 'sweetened yogurt']
}

# Function to check forbidden foods in ingredients
def check_forbidden_foods(ingredients_input, forbidden_foods):
    forbidden_categories = {}

    for ingredient in ingredients_input:
        ingredient_lower = ingredient.lower()
        for category, foods_list in forbidden_foods.items():
            for food in foods_list:
                if food.lower() in ingredient_lower:
                    if category in forbidden_categories:
                        forbidden_categories[category].append(ingredient)
                    else:
                        forbidden_categories[category] = [ingredient]

    return forbidden_categories

def recommend_suitable_products(product_name, df, conditions):
    input_product = df[df["product_name"].str.lower() == product_name.lower()]
    if input_product.empty:
        return "Product not found in the database."
    input_product = input_product.iloc[0]
    unsuitable = any(input_product[condition] == 1 for condition in conditions)
    
    if not unsuitable:
        return f"The product '{input_product['product_name']}' is suitable for the given conditions."
    
    suitable_df = df.copy()
    for condition in conditions:
        suitable_df = suitable_df[suitable_df[condition] == 0]

    if suitable_df.empty:
        return "No suitable products found."
    
    # Vectorize and compute cosine similarity only for suitable products
    vectorizer = CountVectorizer()
    count_matrix = vectorizer.fit_transform(suitable_df["processed_ingredients"])
    input_vector = vectorizer.transform([input_product["processed_ingredients"]])
    
    cosine_sim = cosine_similarity(input_vector, count_matrix).flatten()
    suitable_df["similarity"] = cosine_sim
    
    # Recommend top 3 most similar suitable products
    recommendations = suitable_df.sort_values(by="similarity", ascending=False).head(1)
    return recommendations["product_code"].tolist()


@app.route('/check/<string:product_name>&<path:ingredients_list>&<path:conditions>', methods=['GET'])
def check_product(product_name, ingredients_list, conditions):
    global df

    # Split the comma-separated strings into lists
    ingredients_list = ingredients_list.split(',')
    conditions = conditions.split(',')

    forbidden_categories = check_forbidden_foods(ingredients_list, forbidden_foods)
    if forbidden_categories:
        conditions = list(forbidden_categories.keys())
        result = {
            'product': product_name,
            'status': 'not suitable',
            'conditions': conditions,
            'forbidden_foods': forbidden_categories
        }
    else:
        if df[df["product_name"].str.lower() == product_name.lower()].empty:
            new_product = {
                'product_name': product_name,
                'ingredients_text': ', '.join(ingredients_list),
                'obesity': 1 if 'obesity' in conditions else 0,
                'high_cholesterol': 1 if 'high_cholesterol' in conditions else 0,
                'high_blood_pressure': 1 if 'high_blood_pressure' in conditions else 0,
                'diabetes': 1 if 'diabetes' in conditions else 0
            }
            df = df.append(new_product, ignore_index=True)
        
        result = {
            'product': product_name,
            'status': 'suitable',
            'conditions': [],
            'forbidden_foods': {}
        }
    
    return jsonify(result)




@app.route('/recommend/<int:product_code>&<string:product_name>&<path:ingredients_list>&<path:conditions>', methods=['GET'])
def recommend_get(product_code, product_name, ingredients_list, conditions):
    global df  # Declare df as a global variable

    # Split the comma-separated strings into lists
    ingredients_list = ingredients_list.split(',')
    conditions = conditions.split(',')

    # Check forbidden foods
    forbidden_categories = check_forbidden_foods(ingredients_list, forbidden_foods)
    
    if forbidden_categories:
        # Get conditions from forbidden categories
        conditions = list(forbidden_categories.keys())
        
        # Add the product to the database if not present
        if df[df["product_name"].str.lower() == product_name.lower()].empty:
            new_row = {
                'product_code': product_code,
                'product_name': product_name,
                'ingredients_text': ', '.join(ingredients_list),
                'obesity': 1 if 'obesity' in conditions else 0,
                'high_cholesterol': 1 if 'high_cholesterol' in conditions else 0,
                'high_blood_pressure': 1 if 'high_blood_pressure' in conditions else 0,
                'diabetes': 1 if 'diabetes' in conditions else 0,
                'processed_ingredients': preprocess_text(', '.join(ingredients_list))
            }
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        
        # Recommend suitable products
        recommendations = recommend_suitable_products(product_name, df, conditions)
        return jsonify({'id': product_code, 'product': product_name, 'status': 'not suitable', 'recommendations': recommendations})
    else:
        return jsonify({'id': product_code, 'product': product_name, 'status': 'suitable for all conditions'})


# Define sample data for intent classification
training_data = [
 ('Can diet affect liver function and detoxification?', 'diet_liver_function_detoxification'), 
 ('What strategies promote gut microbiome diversity through diet?', 'gut_microbiome_diversity_promotion_strategies'),
 ('How can I create a balanced vegetarian meal plan?', 'balanced_vegetarian_meal_plan_creation'), 
 ('Does diet influence blood sugar regulation and insulin sensitivity?', 'diet_blood_sugar_regulation_insulin_sensitivity'),
 ('What are some iron-rich plant-based foods for iron deficiency?', 'iron_rich_plant_based_foods_iron_deficiency'),
 ('How do I maintain a nutrient-rich gluten-free diet?', 'nutrient_rich_gluten_free_diet_maintenance'), 
 ('What are good calcium and vitamin D combinations for health?', 'calcium_vitamin_d_combinations_health'), 
 ('Can diet affect heart health and cholesterol levels?', 'diet_heart_health_cholesterol_levels'),
 ('What are omega-3 sources for vegetarians and vegans?', 'omega3_sources_vegetarians_vegans'),
 ('How can I include more probiotic-rich foods for digestion?', 'probiotic_rich_foods_digestion_inclusion'),
 ('What nutrient-dense snacks sustain energy levels?', 'nutrient_dense_snacks_energy_sustainment'),
 ('Does diet impact hormonal balance in women?', 'diet_hormonal_balance_women'),
 ('What strategies reduce sodium intake without losing flavor?', 'sodium_intake_reduction_flavor_retention'),
 ('How do I add plant-based proteins for muscle maintenance?', 'plant_based_proteins_muscle_maintenance_addition'),
 ('What potassium-rich foods promote heart health?', 'potassium_rich_foods_heart_health'),
 ('Can diet affect cognitive function and brain health?', 'diet_cognitive_function_brain_health'),
 ('What are vitamin C sources for immune support?', 'vitamin_c_sources_immune_support'),
 ('How do I plan meals supporting healthy aging?', 'healthy_aging_supportive_meal_planning'),
 ('What are some zinc-rich foods for immune health?', 'zinc_rich_foods_immune_health'),
 ('Can diet impact energy levels and overall vitality?', 'diet_energy_levels_vitality_impact'),
 ('What folate-rich foods support prenatal health?', 'folate_rich_foods_prenatal_health_support'),
 ('How can I maintain a nutrient-rich diet with food allergies?', 'nutrient_rich_diet_food_allergies_management'),
 ('What hydration strategies promote kidney health?', 'hydration_kidney_health_strategies'),
 ('Does diet affect skin health and aging?', 'diet_skin_health_aging_impact'),
 ('What are vitamin E sources for skin protection?', 'vitamin_e_sources_skin_protection'),
 ('How do I incorporate antioxidants for overall health?', 'antioxidants_incorporation_overall_health'),
 ('What macronutrient balance supports energy and metabolism?', 'macronutrient_balance_energy_metabolism'),
 ('Can diet impact sleep quality and restfulness?', 'diet_sleep_quality_restfulness'),
 ('What are magnesium-rich foods for relaxation?', 'magnesium_rich_foods_relaxation'),
 ('How can I plan meals for weight management?', 'weight_management_meal_planning'),
 ('What are vitamin A sources for vision health?', 'vitamin_a_sources_vision_health'),
 ('Does diet influence gut-brain communication?', 'diet_gut_brain_communication'),
 ('What promotes nutrient absorption and digestive efficiency?', 'nutrient_absorption_digestive_efficiency'),
 ('How do I include whole foods in my diet?', 'whole_foods_inclusion_diet'),
 ('What are selenium-rich foods for antioxidant activity?', 'selenium_rich_foods_antioxidant_activity'),
 ('Can diet impact inflammation and immune response?', 'diet_inflammation_immune_response'),
 ('What are vitamin K sources for blood clotting?', 'vitamin_k_sources_blood_clotting'),
 ('How do I incorporate phytonutrients for health benefits?', 'phytonutrients_incorporation_health_benefits'),
 ('What fiber-rich foods support digestive health?', 'fiber_rich_foods_digestive_health'),
 ('Can diet contribute to better immune defense?', 'diet_immune_defense'),
 ('What are B-vitamin sources for energy and mood?', 'b_vitamin_sources_energy_mood'),
 ('How can I support athletic performance with diet?', 'athletic_performance_support_diet'),
 ('What are prebiotic-rich foods for gut health?', 'prebiotic_rich_foods_gut_health'),
 ('Can diet impact heart rate variability?', 'diet_heart_rate_variability'),
 ('What are vitamin D sources for immune support?', 'vitamin_d_sources_immune_support'),
 ('How can I include superfoods in my meals?', 'superfoods_inclusion_meals'),
 ('What omega-6 sources offer anti-inflammatory benefits?', 'omega6_sources_anti_inflammatory'),
 ('Can diet contribute to better mitochondrial function?', 'diet_mitochondrial_function'),
 ('What are vitamin B-complex sources for brain health?', 'vitamin_b_complex_sources_brain_health'),
 ('How do I create a meal plan for gut healing?', 'meal_plan_gut_healing'),
 ('What are immune-boosting foods for wellness?', 'immune_boosting_foods_wellness'),
 ('Can diet impact neurotransmitter balance?', 'diet_neurotransmitter_balance'),
 ('What magnesium-rich foods aid relaxation?', 'magnesium_rich_foods_relaxation_aid'),
 ('How can I incorporate adaptogens into my diet?', 'adaptogens_incorporation_diet'),
 ('What are zinc-rich foods for immune support?', 'zinc_rich_foods_immune_support'),
 ('Can diet affect blood flow and cardiovascular health?', 'diet_blood_flow_cardiovascular_health'),
 ('What are vitamin E sources for overall well-being?', 'vitamin_e_sources_overall_well_being'),
 ('How do I include antioxidants for health benefits?', 'antioxidants_inclusion_health_benefits'),
 ('What fiber-rich foods promote heart and digestive health?', 'fiber_rich_foods_heart_digestive_health'),
 ('Can diet contribute to better immune response?', 'diet_immune_response'),
 ('How can I plan meals for healthy aging and brain function?', 'healthy_aging_brain_function_meal_planning'),
 ('Can diet impact energy levels and overall well-being?', 'diet_energy_levels_well_being_impact'),
 ('Does dietary intake influence the function of the liver and its detoxification processes?', 'diet_liver_function_detoxification'),
 ('What dietary approaches can be employed to enhance the diversity of gut microbiota?', 'gut_microbiome_diversity_promotion_strategies'),
 ('How can I structure a meal plan that ensures a balanced diet while adhering to vegetarian principles?', 'balanced_vegetarian_meal_plan_creation'),
 ('In what ways does diet impact the regulation of blood sugar levels and sensitivity to insulin?', 'diet_blood_sugar_regulation_insulin_sensitivity'),
 ('What plant-based foods are rich sources of iron and can help address iron deficiency?', 'iron_rich_plant_based_foods_iron_deficiency'),
 ('How can I ensure my gluten-free diet remains rich in essential nutrients?', 'nutrient_rich_gluten_free_diet_maintenance'),
 ('What combinations of calcium and vitamin D are beneficial for overall health when included in the diet?', 'calcium_vitamin_d_combinations_health'),
 ('Can dietary choices affect heart health and influence cholesterol levels?', 'diet_heart_health_cholesterol_levels'),
 ('What are the primary sources of omega-3 fatty acids suitable for vegetarians and vegans?', 'omega3_sources_vegetarians_vegans'),
 ('How can I incorporate more probiotic-rich foods into my diet to support digestion?', 'probiotic_rich_foods_digestion_inclusion'),
 ('Which nutrient-dense snacks are effective in sustaining energy levels?', 'nutrient_dense_snacks_energy_sustainment'),
 ('Is there a connection between diet and hormonal balance, especially in women?', 'diet_hormonal_balance_women'),
 ('What strategies can be employed to reduce sodium intake without compromising flavor in food?', 'sodium_intake_reduction_flavor_retention'),
 ('How can I incorporate plant-based proteins into my diet to support muscle maintenance?', 'plant_based_proteins_muscle_maintenance_addition'),
 ('What potassium-rich foods are beneficial for promoting heart health?', 'potassium_rich_foods_heart_health'),
 ('Can dietary habits influence cognitive function and contribute to brain health?', 'diet_cognitive_function_brain_health'),
 ('What are the key sources of vitamin C that support immune function?', 'vitamin_c_sources_immune_support'),
 ('How can I plan meals that promote healthy aging and overall well-being?', 'healthy_aging_supportive_meal_planning'),
 ('Which foods are rich in zinc and support immune health?', 'zinc_rich_foods_immune_health'),
 ('Does diet play a role in impacting energy levels and overall vitality?', 'diet_energy_levels_vitality_impact'),
 ('What folate-rich foods are recommended to support prenatal health?', 'folate_rich_foods_prenatal_health_support'),
 ('How can I maintain a diet rich in nutrients while managing food allergies?', 'nutrient_rich_diet_food_allergies_management'),
 ('What strategies can I adopt to promote kidney health through hydration?', 'hydration_kidney_health_strategies'),
 ('Is there a correlation between diet, skin health, and the aging process?', 'diet_skin_health_aging_impact'),
 ('What are the sources of vitamin E that contribute to skin protection?', 'vitamin_e_sources_skin_protection'),
 ('How can I ensure my diet includes a variety of antioxidants for overall health benefits?', 'antioxidants_incorporation_overall_health'),
 ('What is the ideal balance of macronutrients that supports energy production and metabolism?', 'macronutrient_balance_energy_metabolism'),
 ('Can dietary choices influence sleep quality and promote restfulness?', 'diet_sleep_quality_restfulness'),
 ('What foods are rich in magnesium and aid in relaxation?', 'magnesium_rich_foods_relaxation'),
 ('How can I create meal plans that support weight management goals?', 'weight_management_meal_planning'),
 ('Which foods are good sources of vitamin A for maintaining vision health?', 'vitamin_a_sources_vision_health'),
 ('Is there a relationship between diet and gut-brain communication?', 'diet_gut_brain_communication'),
 ('What strategies enhance nutrient absorption and improve digestive efficiency?', 'nutrient_absorption_digestive_efficiency'),
 ('How can I incorporate whole foods into my diet for optimal nutrition?', 'whole_foods_inclusion_diet'),
 ('What are the sources of selenium that offer antioxidant benefits?', 'selenium_rich_foods_antioxidant_activity'),
 ('Can diet influence inflammation levels and impact immune response?', 'diet_inflammation_immune_response'),
 ('What are the primary sources of vitamin K that contribute to blood clotting?', 'vitamin_k_sources_blood_clotting'),
 ('How can I include phytonutrients in my diet to maximize health benefits?', 'phytonutrients_incorporation_health_benefits'),
 ('Which fiber-rich foods are effective in supporting digestive health?', 'fiber_rich_foods_digestive_health'),
 ('Can dietary choices contribute to a stronger immune defense?', 'diet_immune_defense'),
 ('What foods are rich in B-vitamins and support energy levels and mood?', 'b_vitamin_sources_energy_mood'),
 ('How can diet support athletic performance and recovery?', 'athletic_performance_support_diet'),
 ('What prebiotic-rich foods are beneficial for gut health?', 'prebiotic_rich_foods_gut_health'),
 ('Is there a connection between diet and heart rate variability?', 'diet_heart_rate_variability'),
 ('What are the main sources of vitamin D that support immune function?', 'vitamin_d_sources_immune_support'),
 ('How can I incorporate superfoods into my meals for added nutritional benefits?', 'superfoods_inclusion_meals'),
 ('Which omega-6 sources offer anti-inflammatory properties?', 'omega6_sources_anti_inflammatory'),
 ('Can dietary choices improve mitochondrial function?', 'diet_mitochondrial_function'),
 ('What are the sources of vitamin B-complex that support brain health?', 'vitamin_b_complex_sources_brain_health'),
 ('How do I design a meal plan that promotes gut healing?', 'meal_plan_gut_healing'),
 ('What foods are considered immune-boosting for overall wellness?', 'immune_boosting_foods_wellness'),
 ('Can diet influence neurotransmitter balance and affect mood?', 'diet_neurotransmitter_balance'),
 ('What magnesium-rich foods aid in relaxation and stress reduction?', 'magnesium_rich_foods_relaxation_aid'),
 ('How can I include adaptogens in my diet for their health benefits?', 'adaptogens_incorporation_diet'),
 ('What are the sources of zinc that support immune function?', 'zinc_rich_foods_immune_support'),
 ('Can diet impact blood flow and cardiovascular health?', 'diet_blood_flow_cardiovascular_health'),
 ('What are the sources of vitamin E that contribute to overall well-being?', 'vitamin_e_sources_overall_well_being'),
 ('How do I incorporate antioxidants into my diet for their health benefits?', 'antioxidants_inclusion_health_benefits'),
 ('Which fiber-rich foods promote heart health and aid in digestion?', 'fiber_rich_foods_heart_digestive_health'),
 ('Can diet contribute to improved immune response and overall health?', 'diet_immune_response'),
 ('How can I plan meals that support healthy aging and brain function?', 'healthy_aging_brain_function_meal_planning'),
 ('Can dietary choices impact energy levels and overall well-being?', 'diet_energy_levels_well_being_impact'),
 ('Why is vitamin K crucial for overall health, and which foods are abundant in this essential nutrient?',"important_vitamin_K"),
 ('How significant is vitamin K in maintaining good health, and which food sources are known for their richness in this essential nutrient?',"important_vitamin_K"),
 ('What is the importance of vitamin K for the body and health and what foods are rich in it?','important_vitamin_K')
 # Add more training data examples here
]
additional_training_data = [
     ('What are dietary considerations for managing hypertension?','hypertension_diet_considerations'),
     ('How can nutrition play a role in controlling high blood pressure?','hypertension_diet_considerations'),
     ('Which eating plan is best for someone diagnosed with high blood pressure?','hypertension_diet_considerations'),
     ('Which diet is effective for lowering blood pressure in hypertensive patients?','hypertension_diet_considerations'),
     ('Can diet play a role in managing arthritis symptoms?','arthritis_diet_management'),
     ('What are dietary guidelines for individuals with irritable bowel syndrome (IBS)?','ibs_dietary_guidelines'),
     ('How can nutrition support management of osteoporosis?','osteoporosis_nutrition_support'),
     ('Are there specific diets that can help manage autoimmune diseases?','autoimmune_disease_diets'),
     ('What foods should be avoided in a kidney-friendly diet?','kidney_friendly_diet_avoided_foods'),
     ('How can nutrition support management of chronic obstructive pulmonary disease (COPD)?','copd_nutrition_support'),
     ('What are dietary recommendations for individuals with celiac disease?','celiac_disease_diet_recommendations'),
     ('Can diet contribute to managing symptoms of depression and anxiety?','diet_depression_anxiety_management'),
     ("How can nutrition support management of Crohn's disease and ulcerative colitis?",'ibd_nutrition_support'),
     ('What are dietary considerations for individuals with liver disease?','liver_disease_diet_considerations'),
     ('Can diet play a role in managing symptoms of fibromyalgia?','fibromyalgia_diet_management'),
     ('What foods should be avoided in a migraine-preventive diet?','migraine_preventive_diet_avoided_foods'),
     ('How can nutrition support management of multiple sclerosis (MS)?','ms_nutrition_support'),
     ('What are dietary recommendations for individuals with heart failure?','heart_failure_diet_recommendations'),
     ('Can diet play a role in managing symptoms of rheumatoid arthritis?','rheumatoid_arthritis_diet_management'),
     ("How can nutrition support management of Parkinson's disease?",'parkinsons_nutrition_support'),
     ('What are dietary considerations for individuals with type 2 diabetes?','type_2_diabetes_diet_considerations'),
     ('I suffer from type 2 diabetes and I need a diet from you','type_2_diabetes_diet_considerations'),
     ('Can diet play a role in managing symptoms of asthma?','asthma_diet_management'),
     ('What foods should be avoided in a gluten-free diet for individuals with non-celiac gluten sensitivity?','ncgs_gluten_free_diet_avoided_foods'),
     ("How can nutrition support management of Alzheimer's disease?",'alzheimers_nutrition_support'),
     ('What are dietary recommendations for individuals with high cholesterol?','high_cholesterol_diet_recommendations'),
     ('Can diet contribute to managing symptoms of inflammatory bowel disease (IBD)?','ibd_diet_management'),
     ('How can nutrition support management of epilepsy?','epilepsy_nutrition_support'),
     ('What foods should be avoided in a gout-friendly diet?','gout_friendly_diet_avoided_foods'),
     ('Can diet play a role in managing symptoms of endometriosis?','endometriosis_diet_management'),
     ('How can nutrition support management of chronic kidney disease?','ckd_nutrition_support'),
     ('What are dietary considerations for individuals with hypothyroidism?','hypothyroidism_diet_considerations'),
     ('Can diet contribute to managing symptoms of eczema?','eczema_diet_management'),
     ('How can nutrition support management of chronic pain conditions?','chronic_pain_nutrition_support'),
     ('What foods should be avoided in a low-FODMAP diet for individuals with digestive issues?','low_fodmap_avoided_foods'),
     ('Can diet contribute to managing symptoms of PCOS?', 'pcos_diet_management'),
     ('How can nutrition support management of sleep disorders?','sleep_disorders_nutrition_support'),
     ('What are dietary recommendations for individuals with hypertension and heart disease?','hypertension_heart_disease_diet_recommendations'),  
     ('How can nutrition support management of ADHD?', 'adhd_nutrition_support'),
     ('What foods should be avoided in an anti-inflammatory diet for individuals with inflammation-related conditions?','anti_inflammatory_avoided_foods'),
     ('Can diet play a role in managing symptoms of anxiety disorders?','anxiety_disorders_diet_management'),
     ('How can nutrition support management of autoimmune thyroid disorders?','autoimmune_thyroid_nutrition_support'),
     ('What are dietary considerations for individuals with chronic fatigue syndrome?','chronic_fatigue_syndrome_diet_considerations'),
     ('Can diet contribute to managing symptoms of allergies?','allergies_diet_management'),
     ('How can nutrition support management of bipolar disorder?','bipolar_disorder_nutrition_support'),
     ('What foods should be avoided in a low-histamine diet for individuals with histamine intolerance?','low_histamine_avoided_foods'),
     ('Can diet contribute to managing symptoms of chronic migraines?','chronic_migraines_diet_management'),       
     ('How can nutrition support management of thyroid disorders?','thyroid_disorders_nutrition_support'),
     ('What are dietary recommendations for individuals with fibromyalgia?','fibromyalgia_diet_recommendations'),
     ('Can diet contribute to managing symptoms of ADHD in children?','adhd_children_diet_management'),
     ('How can nutrition support management of irritable bowel syndrome (IBS) with constipation?','ibs_constipation_nutrition_support'),
     ('What foods should be avoided in a low-sugar diet for individuals with insulin resistance?', 'low_sugar_avoided_foods'),
     ('Can diet play a role in managing symptoms of chronic pain?','chronic_pain_diet_management'),        
     ('How can nutrition support management of postpartum depression?','postpartum_depression_nutrition_support'),
     ('What are dietary considerations for individuals with anxiety disorders?','anxiety_disorders_diet_considerations'),
     ('How can nutrition support management of chronic migraines?','chronic_migraines_nutrition_support'),
     ('What foods should be avoided in a low-oxalate diet for individuals with kidney stones?','low_oxalate_avoided_foods'),
     ('Can diet play a role in managing symptoms of seasonal allergies?','seasonal_allergies_diet_management'),
     ('How can nutrition support management of depression?','depression_nutrition_support'),
     ('What are dietary recommendations for individuals with bipolar disorder?','bipolar_disorder_diet_recommendations'),
     ('Can diet contribute to managing symptoms of insomnia?','insomnia_diet_management'),
     ('How can nutrition support management of anxiety?','anxiety_nutrition_support'),
     ('How can nutrition support management of ADHD in children?','adhd_children_nutrition_support'),
     ('What are dietary considerations for individuals with chronic migraines?','chronic_migraines_diet_considerations'),
     ('Can diet contribute to managing symptoms of IBS with diarrhea?','ibs_diarrhea_diet_management'),
     ('How can nutrition support management of insulin resistance?','insulin_resistance_nutrition_support'),
     ("How can nutrition support management of Crohn's disease?",'crohns_disease_nutrition_support'),
     ('What are dietary recommendations for individuals with anxiety disorders?','anxiety_disorders_diet_recommendations'),
     ('How can diet affect the symptoms of psoriasis?', 'psoriasis_diet_impact'),
     ('What dietary strategies can help manage symptoms of lupus?','lupus_symptom_management'),
     ('Are there specific foods that can exacerbate symptoms of gout?','gout_symptom_exacerbating_foods'),
     ('Can diet play a role in managing symptoms of interstitial cystitis?','interstitial_cystitis_diet_management'),
     ('What are dietary considerations for individuals with chronic kidney disease and diabetes?','ckd_diabetes_diet_considerations'),
     ('How can nutrition support management of anxiety and panic disorders?','anxiety_panic_disorders_nutrition_support'),         
     ('How can nutrition support management of chronic sinusitis?','chronic_sinusitis_nutrition_support'),
     ('What foods should be avoided in a low-tyramine diet for individuals with migraines?','low_tyramine_avoided_foods'),
     ('How can nutrition support management of osteoarthritis?','osteoarthritis_nutrition_support'),
     ('What are dietary considerations for individuals with fatty liver disease?','fatty_liver_disease_diet_considerations'),
     ('How can nutrition support management of ADHD in adults?','adhd_adults_nutrition_support'),
     ('Can diet contribute to managing symptoms of chronic fatigue syndrome?','chronic_fatigue_syndrome_diet_management'),
     ('How can nutrition support management of diverticulitis?','diverticulitis_nutrition_support'),
     ('What are dietary recommendations for individuals with hypertension and kidney disease?','hypertension_kidney_disease_diet_recommendations'),
     ('How can nutrition support management of fibromyalgia pain?','fibromyalgia_pain_nutrition_support'),
     ('How can nutrition support management of rheumatoid arthritis?','rheumatoid_arthritis_nutrition_support'),
     ('What are dietary considerations for individuals with gastroparesis?','gastroparesis_diet_considerations'),
     ('Can diet play a role in managing symptoms of menopause?','menopause_symptom_management'),
     ('How can nutrition support management of fibromyalgia fatigue?','fibromyalgia_fatigue_nutrition_support'),
     ('What are dietary recommendations for individuals with hypoglycemia?','hypoglycemia_diet_recommendations'),
     ('For managing hypertension, what dietary considerations should be taken into account?', 'hypertension_diet_considerations'),
    ('Can diet aid in managing symptoms of arthritis?', 'arthritis_diet_management'),
    ('What dietary guidelines are recommended for individuals with irritable bowel syndrome (IBS)?', 'ibs_dietary_guidelines'),
    ('How can nutrition assist in the management of osteoporosis?', 'osteoporosis_nutrition_support'),
    ('Are there specific diets that can be beneficial for managing autoimmune diseases?', 'autoimmune_disease_diets'),
    ('Which foods should individuals avoid in a kidney-friendly diet?', 'kidney_friendly_diet_avoided_foods'),
    ('How can nutrition be supportive in managing chronic obstructive pulmonary disease (COPD)?', 'copd_nutrition_support'),
    ('What are the dietary recommendations for individuals diagnosed with celiac disease?', 'celiac_disease_diet_recommendations'),
    ('Does diet play a role in managing symptoms of depression and anxiety?', 'diet_depression_anxiety_management'),
    ("How can nutrition help support individuals with Crohn's disease and ulcerative colitis?", 'ibd_nutrition_support'),
    ('What should be considered in the dietary plan for individuals with liver disease?', 'liver_disease_diet_considerations'),
    ('Can diet help alleviate symptoms associated with fibromyalgia?', 'fibromyalgia_diet_management'),
    ('Which foods should be avoided in a diet aiming to prevent migraines?', 'migraine_preventive_diet_avoided_foods'),
    ('How can nutrition support individuals with multiple sclerosis (MS)?', 'ms_nutrition_support'),
    ('What are the dietary recommendations for individuals managing heart failure?', 'heart_failure_diet_recommendations'),
    ("How can nutrition support individuals with Parkinson's disease?", 'parkinsons_nutrition_support'),
    ('What dietary considerations should individuals with type 2 diabetes keep in mind?', 'type_2_diabetes_diet_considerations'),
    ('Can diet help manage symptoms of asthma?', 'asthma_diet_management'),
    ('What foods should individuals with non-celiac gluten sensitivity avoid in a gluten-free diet?', 'ncgs_gluten_free_diet_avoided_foods'),
    ("How can nutrition support individuals with Alzheimer's disease?", 'alzheimers_nutrition_support'),
    ('What dietary recommendations are beneficial for individuals with high cholesterol?', 'high_cholesterol_diet_recommendations'),
    ('How can individuals with high cholesterol manage their condition through nutrition?','high_cholesterol_diet_recommendations'),
    ('What nutritional approach should be taken to reduce cholesterol levels effectively?','high_cholesterol_diet_recommendations'),
    ('What is the best nutritional therapy for patients dealing with high cholesterol?','high_cholesterol_diet_recommendations'),
    ('Can diet assist in managing symptoms of inflammatory bowel disease (IBD)?', 'ibd_diet_management'),
    ('How can nutrition support individuals with epilepsy?', 'epilepsy_nutrition_support'),
    ('Which foods should be avoided in a diet aimed at helping those with gout?', 'gout_friendly_diet_avoided_foods'),
    ('How can nutrition be supportive for individuals with chronic kidney disease?', 'ckd_nutrition_support'),
    ('What are the dietary considerations for individuals with hypothyroidism?', 'hypothyroidism_diet_considerations'),
    ('Can diet help manage symptoms of eczema?', 'eczema_diet_management'),
    ('How can nutrition support individuals with chronic pain conditions?', 'chronic_pain_nutrition_support'),
    ('What foods should individuals with digestive issues avoid in a low-FODMAP diet?', 'low_fodmap_avoided_foods'),                
    ('How can nutrition support individuals with sleep disorders?', 'sleep_disorders_nutrition_support'),
    ('What are the dietary recommendations for individuals with hypertension and heart disease?', 'hypertension_heart_disease_diet_recommendations'),
    ('Can diet play a role in managing symptoms of migraines?', 'migraines_diet_management'),
    ('How can nutrition support individuals with ADHD?', 'adhd_nutrition_support'),
    ('What foods should individuals with inflammation-related conditions avoid in an anti-inflammatory diet?', 'anti_inflammatory_avoided_foods'),
    ('Can diet assist in managing symptoms of anxiety disorders?', 'anxiety_disorders_diet_management'),
    ('How can nutrition support individuals with autoimmune thyroid disorders?', 'autoimmune_thyroid_nutrition_support'),
    ('What dietary considerations should individuals with chronic fatigue syndrome keep in mind?', 'chronic_fatigue_syndrome_diet_considerations'),
    ('Can diet help manage symptoms of allergies?', 'allergies_diet_management'),
    ('How can nutrition support individuals with bipolar disorder?', 'bipolar_disorder_nutrition_support'),
    ('What foods should individuals with histamine intolerance avoid in a low-histamine diet?', 'low_histamine_avoided_foods'),
    ('How can nutrition support individuals with thyroid disorders?', 'thyroid_disorders_nutrition_support'),
    ('What are the dietary recommendations for individuals with fibromyalgia?', 'fibromyalgia_diet_recommendations'),
    ('Can diet assist in managing symptoms of ADHD in children?', 'adhd_children_diet_management'),
    ('How can nutrition support individuals with irritable bowel syndrome (IBS) experiencing constipation?', 'ibs_constipation_nutrition_support'),
    ('What foods should individuals with insulin resistance avoid in a low-sugar diet?', 'low_sugar_avoided_foods'),
    ('How can nutrition support individuals with postpartum depression?', 'postpartum_depression_nutrition_support'),
    ('What are the dietary considerations for individuals with anxiety disorders?', 'anxiety_disorders_diet_considerations'),
    ('How can nutrition support individuals with chronic migraines?', 'chronic_migraines_nutrition_support'),
    ('What foods should individuals with kidney stones avoid in a low-oxalate diet?', 'low_oxalate_avoided_foods'),
    ('How can nutrition support individuals with depression?', 'depression_nutrition_support'),
    ('What are the dietary recommendations for individuals with bipolar disorder?', 'bipolar_disorder_diet_recommendations'),
    ('Can diet assist in managing symptoms of insomnia?', 'insomnia_diet_management'),
    ('How can nutrition support individuals with anxiety?', 'anxiety_nutrition_support'),
    ('How can nutrition support individuals with ADHD in children?', 'adhd_children_nutrition_support'),
    ('What are the dietary considerations for individuals with chronic migraines?', 'chronic_migraines_diet_considerations'),
    ('How can nutrition support individuals with insulin resistance?', 'insulin_resistance_nutrition_support'),
    ("How can nutrition support individuals with Crohn's disease?", 'crohns_disease_nutrition_support'),
    ('What are the dietary recommendations for individuals with anxiety disorders?', 'anxiety_disorders_diet_recommendations'),
    ('How can diet impact the symptoms of psoriasis?', 'psoriasis_diet_impact'),
    ('Which specific foods can exacerbate symptoms of gout?', 'gout_symptom_exacerbating_foods'),
    ('What are the dietary considerations for individuals with chronic kidney disease and diabetes?', 'ckd_diabetes_diet_considerations'),
    ('How can nutrition support individuals with anxiety and panic disorders?', 'anxiety_panic_disorders_nutrition_support'),
    ('What are some dietary tips for individuals with liver cirrhosis?', 'liver_cirrhosis_diet_tips'),
    ('Can diet play a role in managing symptoms of restless leg syndrome (RLS)?', 'rls_symptom_management'),
    ('How can nutrition support individuals with chronic sinusitis?', 'chronic_sinusitis_nutrition_support'),
    ('What foods should individuals with migraines avoid in a low-tyramine diet?', 'low_tyramine_avoided_foods'),
    ('How can nutrition support individuals with osteoarthritis?', 'osteoarthritis_nutrition_support'),
    ('What are the dietary considerations for individuals with fatty liver disease?', 'fatty_liver_disease_diet_considerations'),
    ('How can nutrition support individuals with ADHD in adults?', 'adhd_adults_nutrition_support'),
    ('How can nutrition support individuals with diverticulitis?', 'diverticulitis_nutrition_support'),
    ('What are the dietary recommendations for individuals with hypertension and kidney disease?', 'hypertension_kidney_disease_diet_recommendations'),
    ('Can diet play a role in managing symptoms of obsessive-compulsive disorder (OCD)?', 'ocd_symptom_management'),
    ('How can nutrition support individuals with fibromyalgia pain?', 'fibromyalgia_pain_nutrition_support'),
    ('How can nutrition support individuals with rheumatoid arthritis?', 'rheumatoid_arthritis_nutrition_support'),
    ('What are the dietary considerations for individuals with gastroparesis?', 'gastroparesis_diet_considerations'),
    ('How can nutrition support individuals with fibromyalgia fatigue?', 'fibromyalgia_fatigue_nutrition_support'),
    ('What are the dietary recommendations for individuals with hypoglycemia?', 'hypoglycemia_diet_recommendations'),
    ('Is there a specific dietary plan recommended for individuals managing diabetes?','diabetes_dit_recommendation'),
    ('What dietary approach is commonly recommended for managing blood sugar levels in diabetic patients?','diabetes_dit_recommendation'),
    ('I am a diabetic and I want a diet','diabetes_dit_recommendation'),
    ('What nutritional therapy is suggested for diabetic patients to maintain optimal glycemic control?','diabetes_dit_recommendation'),
    ('What type of dietary approach is recommended to manage blood sugar levels in pregnant women diagnosed with gestational diabetes?','gestational_dit_recommend'),
    ('How can expectant mothers with gestational diabetes control their glucose levels through nutrition?','gestational_dit_recommend'),
    ('I have gestational diabetes,can you recommend me diet?','gestational_dit_recommend'),
    ('What nutritional strategy should be followed by pregnant women with gestational diabetes to maintain healthy blood sugar levels?',"gestational_dit_recommend"),
    ('Which dietary plan is advised for managing gestational diabetes during pregnancy?',"gestational_dit_recommend"),
    ('Is there a prescribed diet for those dealing with diabetes?','diabetes_dit_recommendation'),
    ('What are dietary strategies for individuals managing cardiovascular health?', 'cardiovascular_health_diet_strategies'),
    ('Can diet impact the symptoms of inflammatory skin conditions like eczema?', 'eczema_symptom_management'),
    ('What are dietary considerations for individuals with chronic kidney disease and hypertension?', 'ckd_hypertension_diet_considerations'),
    ('Are there specific diets that can help manage symptoms of autoimmune disorders?', 'autoimmune_disorder_symptom_management'),
    ('Can diet play a role in managing symptoms of anxiety and depression?', 'anxiety_depression_symptom_management'),
    ('How can nutrition support management of gastrointestinal disorders?', 'gi_disorders_nutrition_support'),
    ('What are dietary recommendations for individuals with lactose intolerance?', 'lactose_intolerance_diet_recommendations'),
    ('Can diet contribute to managing symptoms of attention-deficit/hyperactivity disorder (ADHD)?', 'adhd_symptom_management'),
    ("What dietary strategies should individuals follow for cardiovascular health?", "cardiovascular_health_diet_strategies"),
    ("Can changes in diet help alleviate symptoms of eczema and other inflammatory skin conditions?", "eczema_symptom_management"),
    ("What dietary considerations are important for individuals with both chronic kidney disease and hypertension?", "ckd_hypertension_diet_considerations"),
    ("Are there specific diets that are effective in managing symptoms of autoimmune disorders?", "autoimmune_disorder_symptom_management"),
    ("Can diet adjustments contribute to managing symptoms of anxiety and depression?", "anxiety_depression_symptom_management"),
    ("How can nutrition play a role in supporting individuals with gastrointestinal disorders?", "gi_disorders_nutrition_support"),
    ("What dietary recommendations are beneficial for individuals with lactose intolerance?", "lactose_intolerance_diet_recommendations"),
    ("Can diet interventions help in managing symptoms of attention-deficit/hyperactivity disorder (ADHD)?", "adhd_symptom_management"),
    ("Is there a recommended diet for managing obesity?","obesity_management_diet"),
    ("What dietary changes are advised for individuals looking to manage obesity?","obesity_management_diet"),
    ("What should I eat if I want to lose weight?","obesity_management_diet"),
    ('What types of food are beneficial for weight loss?',"obesity_management_diet"),
    ('How can I modify my eating habits to achieve my weight loss goals?','obesity_management_diet'),
    ('What dietary strategies are recommended to manage low blood pressure effectively?','low_blood_pressure_diet_recommend'),
    ('How can individuals with low blood pressure support their health through nutrition?','low_blood_pressure_diet_recommend'),
    ('What nutritional approach should be taken to raise blood pressure levels in patients with hypotension?','low_blood_pressure_diet_recommend'),
    ('Which foods and dietary practices are advised for addressing low blood pressure?','low_blood_pressure_diet_recommend'),
    ('What is the best nutritional therapy for patients dealing with hypotension?','low_blood_pressure_diet_recommend'),
    ('what is the best diet for low blood pressure?','low_blood_pressure_diet_recommend'),
    ('what is the best diet for hypotension?','low_blood_pressure_diet_recommend'),
    ('I suffer from low blood pressure. I want you to follow a diet','low_blood_pressure_diet_recommend'),
]
training_data += additional_training_data

# Define sample healthcare advice based on different intents
# Define healthcare advice with multiple responses for each intent
# Define healthcare advice with multiple responses for each training question
healthcare_advice = {
    'diet_liver_function_detoxification': [
        "Yes, diet can significantly affect liver function and detoxification. Consuming a balanced diet rich in antioxidants, fiber, and healthy fats supports liver health.",
        "Absolutely, your diet plays a crucial role in liver function and detoxification. Incorporate foods like leafy greens, turmeric, and garlic for liver support.",
    ],
    'gut_microbiome_diversity_promotion_strategies': [
        "Various strategies promote gut microbiome diversity through diet. Include prebiotic-rich foods, fermented foods like yogurt, and dietary fiber for a diverse gut microbiome.",
        "To promote gut microbiome diversity, focus on a diet high in fiber, probiotics, and polyphenol-rich foods like berries and green tea."
    ],
    'balanced_vegetarian_meal_plan_creation': [
        "Creating a balanced vegetarian meal plan involves including a variety of plant-based proteins, whole grains, fruits, and vegetables to ensure you get all essential nutrients.",
        "A well-planned vegetarian meal should include sources of protein such as beans, lentils, tofu, and quinoa, along with plenty of colorful vegetables and healthy fats like avocado and nuts."
    ],
    'diet_blood_sugar_regulation_insulin_sensitivity': [
        "Diet plays a crucial role in blood sugar regulation and insulin sensitivity. Focus on low glycemic index foods, fiber-rich options, and healthy fats to stabilize blood sugar levels.",
        "To regulate blood sugar and improve insulin sensitivity, choose whole foods like leafy greens, lean proteins, and complex carbohydrates while avoiding sugary drinks and processed foods."
    ],
    'iron_rich_plant_based_foods_iron_deficiency': [
        "Iron-rich plant-based foods like lentils, spinach, tofu, and pumpkin seeds are excellent choices to combat iron deficiency and support overall health.",
        "Incorporate iron-rich plant foods into your diet such as chickpeas, quinoa, fortified cereals, and dark leafy greens for a natural boost in iron levels."
    ],
    'nutrient_rich_gluten_free_diet_maintenance': [
        "Maintaining a nutrient-rich gluten-free diet involves choosing whole foods like quinoa, brown rice, fruits, vegetables, lean proteins, and gluten-free grains.",
        "To ensure a nutrient-rich gluten-free diet, focus on incorporating a variety of nutrient-dense foods such as nuts, seeds, legumes, and gluten-free grains like amaranth and millet."
    ],
    'calcium_vitamin_d_combinations_health': [
        "Combining calcium-rich foods like dairy products, leafy greens, and fortified foods with vitamin D sources such as sunlight, fatty fish, and fortified cereals promotes bone health.",
        "Ensure optimal calcium and vitamin D intake by including dairy alternatives like fortified soy milk, tofu, and dark leafy greens in your diet along with exposure to sunlight for vitamin D synthesis."
    ],
    'diet_heart_health_cholesterol_levels': [
        "A heart-healthy diet includes plenty of fruits, vegetables, whole grains, lean proteins, and healthy fats like avocado and olive oil to manage cholesterol levels and support cardiovascular health.",
        "To improve heart health and cholesterol levels, focus on reducing saturated and trans fats, incorporating omega-3 fatty acids from sources like fatty fish and flaxseeds, and maintaining a balanced diet."
    ],
    'omega3_sources_vegetarians_vegans': [
        "Vegetarian and vegan sources of omega-3 include flaxseeds, chia seeds, hemp seeds, walnuts, and algae-based supplements to support brain function and heart health.",
        "Incorporate omega-3-rich foods like flaxseed oil, hempseed oil, walnuts, and seaweed into your diet to ensure adequate intake of essential fatty acids."
    ],
    'probiotic_rich_foods_digestion_inclusion': [
        "Include probiotic-rich foods like yogurt, kefir, sauerkraut, kimchi, and kombucha in your diet to support digestive health and enhance gut flora balance.",
        "To promote healthy digestion, incorporate a variety of probiotic-rich foods such as tempeh, miso, pickles, and fermented vegetables alongside prebiotic foods like bananas, onions, and garlic."
    ],
    'nutrient_dense_snacks_energy_sustainment': [
        "Choose nutrient-dense snacks like mixed nuts, Greek yogurt with berries, hummus with vegetables, and whole grain crackers to sustain energy levels and provide essential nutrients.",
        "Opt for energy-sustaining snacks such as apple slices with almond butter, trail mix, edamame, and cottage cheese to keep you fueled throughout the day."
    ],
    'diet_hormonal_balance_women': [
        "Balancing hormones through diet involves consuming a variety of whole foods, managing stress, getting adequate sleep, and avoiding excessive sugar and processed foods.",
        "Support hormonal balance by focusing on nutrient-rich foods, regular physical activity, stress management techniques like meditation, and sufficient sleep for overall well-being."
    ],
    'sodium_intake_reduction_flavor_retention': [
        "Reduce sodium intake while retaining flavor by using herbs, spices, citrus juices, vinegar, and salt-free seasoning blends to enhance the taste of your meals.",
        "Enhance flavor without adding extra sodium by incorporating fresh herbs, garlic, onions, lemon zest, and homemade sauces or dressings into your cooking."
    ],
    'plant_based_proteins_muscle_maintenance_addition': [
        "Add plant-based proteins like beans, lentils, tofu, tempeh, quinoa, and edamame to your diet to support muscle maintenance, recovery, and overall health.",
        "Incorporate a variety of plant-based protein sources such as chickpeas, black beans, seitan, hemp seeds, and nutritional yeast to ensure adequate protein intake for muscle health."
    ],
    'potassium_rich_foods_heart_health': [
        "Foods rich in potassium like bananas, sweet potatoes, spinach, avocado, and yogurt support heart health by regulating blood pressure and electrolyte balance.",
        "Include potassium-rich foods such as oranges, tomatoes, coconut water, beans, and salmon in your diet to promote heart health and overall well-being."
    ],
    'diet_cognitive_function_brain_health': [
        "A diet rich in antioxidants, omega-3 fatty acids, and brain-boosting nutrients from foods like blueberries, fatty fish, nuts, seeds, and leafy greens supports cognitive function and brain health.",
        "Support brain health and cognitive function by including foods like avocados, olive oil, dark chocolate, turmeric, and green tea in your diet while minimizing processed foods and sugars."
    ],
    'vitamin_c_sources_immune_support': [
        "Boost immune support with vitamin C-rich foods like citrus fruits, strawberries, bell peppers, kiwi, and broccoli to enhance immune function and protect against illnesses.",
        "Incorporate vitamin C sources such as guava, papaya, mango, Brussels sprouts, and kale into your diet for immune support, antioxidant protection, and overall health."
    ],
    'healthy_aging_supportive_meal_planning': [
        "Plan meals supportive of healthy aging by including nutrient-dense foods, lean proteins, healthy fats, whole grains, and plenty of fruits and vegetables for optimal nutrition and vitality.",
        "Support healthy aging with meal plans that prioritize colorful fruits and vegetables, lean proteins like fish and poultry, whole grains, nuts, seeds, and plant-based oils for heart and brain health."
    ],
    'zinc_rich_foods_immune_health': [
        "Boost immune health with zinc-rich foods like oysters, beef, chicken, pumpkin seeds, and lentils to support immune function, wound healing, and overall well-being.",
        "Include zinc sources such as cashews, chickpeas, yogurt, mushrooms, and spinach in your diet for immune system support, skin health, and cell repair."
    ],
    'diet_energy_levels_vitality_impact': [
        "Diet plays a significant role in energy levels and vitality. Choose energy-boosting foods like whole grains, lean proteins, fruits, vegetables, and healthy fats to sustain energy throughout the day.",
        "To impact energy levels and vitality, focus on balanced meals with complex carbohydrates, protein-rich foods, hydration, and regular physical activity for optimal energy production and overall well-being."
    ],
    'folate_rich_foods_prenatal_health_support': [
        "Support prenatal health with folate-rich foods like leafy greens, legumes, fortified cereals, citrus fruits, and avocados to reduce the risk of neural tube defects and promote healthy fetal development.",
        "Incorporate folate sources such as asparagus, broccoli, lentils, beans, and fortified grains into your diet before and during pregnancy for optimal prenatal health and baby's development."
    ],
    'nutrient_rich_diet_food_allergies_management': [
        "Managing food allergies with a nutrient-rich diet involves identifying allergens, reading labels, choosing alternative ingredients, and focusing on whole, unprocessed foods that are safe to consume.",
        "Maintain a nutrient-rich diet while managing food allergies by selecting allergy-safe foods such as fruits, vegetables, gluten-free grains, dairy alternatives, and protein sources that suit your dietary restrictions."
    ],
    'hydration_kidney_health_strategies': [
        "Support kidney health with adequate hydration by drinking plenty of water, herbal teas, and consuming hydrating foods like watermelon, cucumbers, oranges, and celery to promote kidney function and prevent kidney stones.",
        "Incorporate hydration strategies such as drinking water throughout the day, limiting caffeine and alcohol, and consuming foods with high water content to maintain kidney health and overall hydration."
    ],
    'diet_skin_health_aging_impact': [
        "Diet impacts skin health and aging. Include foods rich in antioxidants, vitamins C and E, omega-3 fatty acids, and hydration from water and fruits for glowing, youthful skin.",
        "To combat skin aging and support skin health, focus on a diet with colorful fruits and vegetables, nuts, seeds, oily fish, green tea, and adequate hydration for optimal skin regeneration and elasticity."
    ],
    'vitamin_e_sources_skin_protection': [
        "Protect skin with vitamin E sources like almonds, sunflower seeds, avocado, spinach, and olive oil to defend against UV damage, reduce inflammation, and promote skin healing.",
        "Incorporate vitamin E-rich foods such as hazelnuts, peanuts, mango, kiwi, and wheat germ oil into your diet to support skin protection, repair, and overall health."
    ],
    'antioxidants_incorporation_overall_health': [
        "Incorporate antioxidants into your diet with colorful fruits and vegetables, nuts, seeds, herbs, spices, and green tea to combat oxidative stress, inflammation, and promote overall health.",
        "Boost your intake of antioxidants from foods like berries, dark leafy greens, red cabbage, sweet potatoes, and herbs like turmeric and cinnamon for enhanced immune support and cellular health."
    ],
    'macronutrient_balance_energy_metabolism': [
        "Maintain a macronutrient balance with carbohydrates, proteins, and fats to support energy production, metabolism, and overall nutritional needs based on your activity level and health goals.",
        "Optimize energy and metabolism with a balanced intake of carbohydrates from whole grains, lean proteins, and healthy fats like avocados, nuts, seeds, and olive oil for sustained energy and satiety."
    ],
    'diet_sleep_quality_restfulness': [
        "Diet can impact sleep quality and restfulness. Choose sleep-supportive foods like tart cherries, bananas, almonds, whole grains, and herbal teas to improve sleep duration and quality.",
        "Improve sleep quality by avoiding caffeine and heavy meals before bedtime, incorporating sleep-promoting foods like kiwi, oats, turkey, and chamomile tea, and maintaining a consistent sleep schedule."
    ],
    'magnesium_rich_foods_relaxation': [
        "Promote relaxation with magnesium-rich foods like dark chocolate, almonds, pumpkin seeds, spinach, and bananas to support muscle function, reduce stress, and enhance sleep quality.",
        "Incorporate magnesium sources such as cashews, quinoa, legumes, avocados, and leafy greens into your diet for relaxation, stress relief, and overall well-being."
    ],
    'weight_management_meal_planning': [
        "Plan meals for weight management by focusing on portion control, nutrient density, balanced macronutrients, regular physical activity, and mindful eating habits to support healthy weight goals.",
        "Achieve weight management goals with meal plans that include lean proteins, whole grains, fruits, vegetables, healthy fats, and hydration while avoiding sugary beverages and excessive processed foods."
    ],
    'vitamin_a_sources_vision_health': [
        "Support vision health with vitamin A sources like carrots, sweet potatoes, kale, spinach, and apricots to maintain eye function, night vision, and protect against age-related vision issues.",
        "Incorporate vitamin A-rich foods such as butternut squash, cantaloupe, bell peppers, and liver into your diet to support eye health, immunity, and cell growth."
    ],
    'diet_gut_brain_communication': [
        "Diet influences gut-brain communication. Consume gut-friendly foods like fermented foods, prebiotic fibers, omega-3 fatty acids, and polyphenol-rich foods to support cognitive function and mood regulation.",
        "Enhance gut-brain communication with a diet rich in probiotics, fiber, antioxidants, and healthy fats from foods like yogurt, kefir, oats, berries, and fatty fish for optimal brain health and mental well-being."
    ],
    'nutrient_absorption_digestive_efficiency': [
        "Improve nutrient absorption and digestive efficiency by including probiotic-rich foods, fiber, digestive enzymes, and gut-friendly nutrients like vitamin D, magnesium, and zinc in your diet.",
        "Support nutrient absorption with a balanced diet that includes fermented foods, leafy greens, whole grains, nuts, seeds, and lean proteins to optimize digestive health and nutrient utilization."
    ],
    'whole_foods_inclusion_diet': [
        "Include whole foods in your diet such as fruits, vegetables, whole grains, lean proteins, nuts, seeds, and legumes to benefit from their natural nutrients, fiber, and health-promoting properties.",
        "Opt for whole foods over processed options to maximize nutrient intake, support digestive health, regulate blood sugar levels, and reduce the risk of chronic diseases."
    ],
    'selenium_rich_foods_antioxidant_activity': [
        "Boost antioxidant activity with selenium-rich foods like Brazil nuts, seafood, poultry, eggs, and whole grains to protect cells from oxidative stress and support immune function.",
        "Incorporate selenium sources such as sunflower seeds, mushrooms, oats, brown rice, and lentils into your diet for antioxidant protection, thyroid health, and immune support."
    ],
    'diet_inflammation_immune_response': [
        "Diet can impact inflammation and immune response. Choose anti-inflammatory foods like berries, turmeric, ginger, leafy greens, and fatty fish to support immune function and reduce inflammation.",
        "Support a healthy immune response and reduce inflammation by focusing on a diet rich in antioxidants, omega-3 fatty acids, fiber, and phytonutrients from plant-based foods."
    ],
    'vitamin_k_sources_blood_clotting': [
        "Support blood clotting and bone health with vitamin K sources like kale, spinach, broccoli, Brussels sprouts, and parsley to ensure proper coagulation and calcium utilization.",
        "Incorporate vitamin K-rich foods such as collard greens, Swiss chard, turnip greens, and green peas into your diet for blood clotting, heart health, and bone strength."
    ],
    'phytonutrients_incorporation_health_benefits': [
        "Incorporate phytonutrients into your diet from colorful fruits, vegetables, herbs, spices, teas, and whole grains for their health-promoting benefits, antioxidant properties, and disease prevention.",
        "Maximize health benefits by consuming a rainbow of plant-based foods rich in phytonutrients like flavonoids, carotenoids, polyphenols, and lignans for cellular protection and overall wellness."
    ],
    'fiber_rich_foods_digestive_health': [
        "Promote digestive health with fiber-rich foods like beans, lentils, whole grains, fruits, vegetables, and seeds to support regular bowel movements, gut flora balance, and overall well-being.",
        "Include high-fiber foods such as prunes, artichokes, peas, raspberries, and bran cereals in your diet for digestive regularity, satiety, and long-term health benefits."
    ],
    'diet_immune_defense': [
        "Diet plays a crucial role in immune defense. Consume immune-boosting foods like citrus fruits, garlic, ginger, turmeric, and yogurt to support immune function and resilience against infections.",
        "Boost your immune system with a diet rich in vitamins, minerals, antioxidants, and probiotics from foods like bell peppers, kiwi, almonds, mushrooms, and fermented products."
    ],
    'b_vitamin_sources_energy_mood': [
        "Boost energy and mood with B-vitamin sources like leafy greens, whole grains, legumes, eggs, and dairy products to support neurotransmitter function, metabolism, and mental well-being.",
        "Incorporate B-vitamins such as fortified cereals, nutritional yeast, sunflower seeds, salmon, and avocados into your diet for energy production, stress management, and mood regulation."
    ],
    'athletic_performance_support_diet': [
        "Support athletic performance with a balanced diet that includes lean proteins, complex carbohydrates, healthy fats, hydration, and adequate nutrients for energy, endurance, and recovery.",
        "Optimize athletic performance by fueling your body with nutrient-dense foods like bananas, sweet potatoes, lean meats, whole grains, nuts, and seeds for strength, stamina, and muscle repair."
    ],
    'prebiotic_rich_foods_gut_health': [
        "Promote gut health with prebiotic-rich foods like onions, garlic, bananas, oats, and legumes to nourish beneficial gut bacteria, improve digestion, and enhance overall well-being.",
        "Include prebiotics such as chicory root, Jerusalem artichokes, asparagus, dandelion greens, and flaxseeds in your diet to support gut microbiome diversity and gut-brain health."
    ],
    'diet_heart_rate_variability': [
        "Diet can impact heart rate variability. Consume heart-healthy foods like fatty fish, olive oil, nuts, seeds, berries, and leafy greens to support cardiovascular function and heart rate variability.",
        "Improve heart rate variability with a Mediterranean-style diet rich in whole foods, omega-3 fatty acids, antioxidants, and fiber while reducing processed foods, sugars, and unhealthy fats."
    ],
    'vitamin_d_sources_immune_support': [
        "Support immune support with vitamin D sources like sunlight, fortified foods, fatty fish, eggs, and mushrooms to enhance immune function, bone health, and overall well-being.",
        "Incorporate vitamin D-rich foods such as cod liver oil, fortified dairy products, orange juice, and salmon into your diet for immune system modulation and optimal health."
    ],
    'superfoods_inclusion_meals': [
        "Include superfoods in your meals like berries, kale, quinoa, chia seeds, and green tea for their dense nutrient profiles, antioxidants, and health-boosting properties.",
        "Boost your meals with superfoods such as acai berries, spirulina, goji berries, hemp seeds, and turmeric for their nutritional value, disease-fighting compounds, and overall well-being benefits."
    ],
    'omega6_sources_anti_inflammatory': [
        "Incorporate omega-6 sources like nuts, seeds, avocados, and olive oil in moderation for their anti-inflammatory benefits while maintaining a balanced omega-3 to omega-6 ratio.",
        "Balance omega-6 intake with omega-3 fatty acids from sources like fatty fish, flaxseeds, and walnuts to support overall health, inflammation control, and heart protection."
    ],
    'diet_mitochondrial_function': [
        "Support mitochondrial function with a diet rich in antioxidants, coenzyme Q10, magnesium, and B-vitamins from foods like spinach, almonds, salmon, and legumes for cellular energy production.",
        "Optimize mitochondrial health by including foods such as broccoli, Brussels sprouts, spinach, sardines, and lean meats that provide essential nutrients for mitochondrial function and energy metabolism."
    ],
    'vitamin_b_complex_sources_brain_health': [
        "Support brain health with vitamin B-complex sources like whole grains, eggs, dairy products, leafy greens, and nuts for neurotransmitter synthesis, cognitive function, and mood regulation.",
        "Incorporate vitamin B-complex foods such as fortified cereals, legumes, avocados, poultry, and bananas into your diet to support brain health, memory, and nervous system function."
    ],
    'meal_plan_gut_healing': [
        "Create a meal plan for gut healing by including gut-friendly foods like bone broth, fermented vegetables, prebiotic fibers, and anti-inflammatory foods to promote gut lining repair and microbial balance.",
        "Support gut healing with a meal plan that features foods such as kefir, sauerkraut, ginger, turmeric, and soluble fiber sources like oats, apples, and flaxseeds for digestive health and immune support."
    ],
    'immune_boosting_foods_wellness': [
        "Boost wellness with immune-boosting foods like garlic, ginger, turmeric, mushrooms, and citrus fruits to enhance immune function, reduce inflammation, and promote overall health.",
        "Incorporate immune-boosting nutrients such as zinc, vitamin C, vitamin D, probiotics, and antioxidants from foods like bell peppers, kiwi, yogurt, nuts, and seeds into your diet for optimal wellness."
    ],
    'diet_neurotransmitter_balance': [
        "Support neurotransmitter balance with a diet rich in tryptophan, tyrosine, omega-3 fatty acids, and complex carbohydrates from foods like turkey, fish, nuts, seeds, and whole grains for mood regulation and brain health.",
        "Enhance neurotransmitter function by including serotonin-boosting foods like bananas, oats, walnuts, and dark chocolate alongside dopamine-promoting foods such as avocados, eggs, and lean proteins in your diet."
    ],
    'magnesium_rich_foods_relaxation_aid': [
        "Promote relaxation with magnesium-rich foods like dark chocolate, almonds, pumpkin seeds, spinach, and bananas to support muscle function, reduce stress, and enhance sleep quality.",
        "Incorporate magnesium sources such as cashews, quinoa, legumes, avocados, and leafy greens into your diet for relaxation, stress relief, and overall well-being."
    ],
    'adaptogens_incorporation_diet': [
        "Incorporate adaptogens like ashwagandha, rhodiola, holy basil, and ginseng into your diet to support stress resilience, hormone balance, and overall well-being during periods of physical or emotional stress.",
        "Boost your diet with adaptogenic herbs and mushrooms such as reishi, cordyceps, maca, and licorice root for their adaptogenic properties that help the body cope with stress and promote vitality."
    ],
    'zinc_rich_foods_immune_support': [
        "Boost immune support with zinc-rich foods like oysters, beef, chicken, pumpkin seeds, and lentils to support immune function, wound healing, and overall well-being.",
        "Include zinc sources such as cashews, chickpeas, yogurt, mushrooms, and spinach in your diet for immune system support, skin health, and cell repair."
    ],
    'diet_blood_flow_cardiovascular_health': [
        "Diet can impact blood flow and cardiovascular health. Choose heart-healthy foods like berries, leafy greens, fatty fish, nuts, and olive oil to support circulation, blood vessel health, and heart function.",
        "Improve blood flow and cardiovascular health with a diet rich in nitric oxide-promoting foods like beets, garlic, citrus fruits, dark chocolate, and green leafy vegetables for vasodilation and heart protection."
    ],
    'vitamin_e_sources_overall_well_being': [
        "Support overall well-being with vitamin E sources like almonds, sunflower seeds, avocados, spinach, and olive oil to protect cells from oxidative damage, support skin health, and promote immune function.",
        "Incorporate vitamin E-rich foods such as hazelnuts, peanuts, mango, kiwi, and wheat germ oil into your diet for overall well-being, antioxidant protection, and cellular health."
    ],
    'antioxidants_inclusion_health_benefits': [
        "Incorporate antioxidants into your diet with colorful fruits and vegetables, nuts, seeds, herbs, spices, and green tea to combat oxidative stress, inflammation, and promote overall health.",
        "Boost your intake of antioxidants from foods like berries, dark leafy greens, red cabbage, sweet potatoes, and herbs like turmeric and cinnamon for enhanced immune support and cellular health."
    ],
    'fiber_rich_foods_heart_digestive_health': [
        "Promote heart and digestive health with fiber-rich foods like legumes, whole grains, fruits, vegetables, and seeds to lower cholesterol, support bowel regularity, and reduce the risk of heart disease.",
        "Include fiber-rich foods such as lentils, broccoli, raspberries, whole wheat pasta, and flaxseeds in your diet for heart health, digestive function, and long-term wellness."
    ],
    'diet_immune_response': [
        "Diet plays a crucial role in immune response. Consume immune-boosting foods like citrus fruits, garlic, ginger, turmeric, and yogurt to support immune function and resilience against infections.",
        "Boost your immune system with a diet rich in vitamins, minerals, antioxidants, and probiotics from foods like bell peppers, kiwi, almonds, mushrooms, and fermented products."
    ],
    'healthy_aging_brain_function_meal_planning': [
        "Plan meals for healthy aging and brain function by including nutrient-dense foods, omega-3 fatty acids, antioxidants, and brain-boosting nutrients like berries, leafy greens, fish, and nuts.",
        "Support healthy aging and cognitive function with meal plans that prioritize brain-healthy foods such as salmon, blueberries, walnuts, spinach, and olive oil for memory, focus, and mental clarity."
    ],
    'diet_energy_levels_well_being_impact': [
        "Diet plays a significant role in energy levels and overall well-being. Choose nutrient-dense foods, hydration, balanced meals, and regular physical activity for sustained energy and vitality.",
        "To impact energy levels and well-being, focus on a diet rich in whole foods, lean proteins, complex carbohydrates, healthy fats, and hydration while reducing processed foods and sugars."
    ],
    'hypertension_diet_considerations': [
        "Manage hypertension with a diet rich in fruits, vegetables, whole grains, lean proteins, low-fat dairy, and reduced sodium intake to support blood pressure control and heart health.",
        "Support blood pressure management by limiting sodium, processed foods, saturated fats, and incorporating potassium-rich foods like bananas, sweet potatoes, beans, and leafy greens."
    ],
    'arthritis_diet_management': [
        "Manage arthritis symptoms with an anti-inflammatory diet rich in omega-3 fatty acids, fruits, vegetables, nuts, seeds, and whole grains to reduce inflammation and joint pain.",
        "Incorporate foods like fatty fish, olive oil, turmeric, ginger, berries, and green tea into your diet for their anti-inflammatory properties and potential benefits for arthritis management."
    ],
    'ibs_dietary_guidelines': [
        "Follow dietary guidelines for IBS such as the low-FODMAP diet, which includes avoiding high-FODMAP foods like onions, garlic, certain fruits, and dairy products to alleviate digestive symptoms.",
        "Consider IBS dietary strategies like eating smaller meals, avoiding trigger foods, increasing fiber gradually, staying hydrated, and managing stress for better symptom control and gut health."
    ],
    'osteoporosis_nutrition_support': [
        "Support osteoporosis management with a diet rich in calcium, vitamin D, magnesium, phosphorus, and protein from sources like dairy, leafy greens, nuts, seeds, fortified foods, and lean meats.",
        "Incorporate bone-healthy foods such as sardines, almonds, fortified cereals, broccoli, and tofu into your diet to support bone density, strength, and fracture prevention."
    ],
    'autoimmune_disease_diets': [
        "Manage autoimmune diseases with diets like the autoimmune protocol (AIP) that eliminate potential trigger foods like grains, dairy, legumes, and nightshade vegetables to reduce inflammation and immune reactivity.",
        "Consider anti-inflammatory diets rich in omega-3s, antioxidants, and gut-supporting foods like bone broth, fermented foods, and probiotics to help manage autoimmune symptoms and promote overall wellness."
    ],
    'kidney_friendly_diet_avoided_foods': [
        "Avoid foods high in phosphorus, potassium, sodium, and protein in a kidney-friendly diet, including processed meats, high-phosphorus dairy, canned soups, salty snacks, and certain fruits and vegetables.",
        "Limit phosphorus intake by avoiding foods like colas, processed foods, organ meats, and cheese while prioritizing kidney-friendly choices such as apples, berries, rice, and cauliflower."
    ],
    'copd_nutrition_support': [
        "Support COPD management with a balanced diet that includes lean proteins, healthy fats, complex carbohydrates, antioxidants, and foods rich in vitamins C and E to support lung health and immune function.",
        "Incorporate COPD-friendly foods such as salmon, avocados, oranges, carrots, whole grains, and nuts into your diet for their nutrient content and potential benefits for respiratory health."
    ],
    'celiac_disease_diet_recommendations': [
        "Follow a gluten-free diet to manage celiac disease, avoiding wheat, barley, rye, and cross-contaminated foods while choosing gluten-free grains, fruits, vegetables, proteins, and certified gluten-free products.",
        "Read labels carefully, avoid gluten-containing ingredients, and opt for naturally gluten-free foods like quinoa, rice, potatoes, vegetables, and gluten-free oats to support digestive healing and symptom relief."
    ],
    'diet_depression_anxiety_management': [
        "Manage depression and anxiety with a balanced diet rich in omega-3 fatty acids, B vitamins, magnesium, zinc, antioxidants, and mood-boosting foods like fatty fish, leafy greens, nuts, seeds, and whole grains.",
        "Incorporate stress-reducing foods such as dark chocolate, bananas, almonds, chamomile tea, and probiotics into your diet while limiting caffeine, sugar, alcohol, and processed foods for mental health support."
    ],
    'ibd_nutrition_support': [
        "Support Crohn's disease and ulcerative colitis management with an IBD-friendly diet that includes low-fiber foods, easily digestible proteins, fluids, vitamins, and minerals to reduce flare-ups and support healing.",
        "Consider an elimination diet, specific carbohydrate diet (SCD), or low-residue diet under medical guidance to identify trigger foods and optimize nutrition for better IBD symptom management."
    ],
    'liver_disease_diet_considerations': [
        "Consider dietary considerations for liver disease such as reducing sodium, limiting processed foods, avoiding alcohol, managing protein intake, and focusing on nutrient-dense foods to support liver function and overall health.",
        "Incorporate liver-friendly foods like leafy greens, cruciferous vegetables, lean proteins, whole grains, and fruits while avoiding fried foods, excess sugar, high-fat dairy, and excessive salt for liver support."
    ],
    'fibromyalgia_diet_management': [
        "Manage fibromyalgia symptoms with a balanced diet that includes anti-inflammatory foods, omega-3s, antioxidants, low-glycemic carbohydrates, and nutrient-rich options like fish, vegetables, fruits, and whole grains.",
        "Consider the Mediterranean diet or an anti-inflammatory eating plan to help reduce pain, fatigue, and inflammation associated with fibromyalgia while supporting overall well-being."
    ],
    'migraine_preventive_diet_avoided_foods': [
        "Avoid potential migraine triggers in a migraine-preventive diet, including foods like aged cheese, processed meats, alcohol, caffeine, MSG, artificial sweeteners, and foods high in tyramine and nitrates.",
        "Identify and eliminate trigger foods while prioritizing hydration, balanced meals, regular sleep, stress management, and potential supplements like magnesium and riboflavin for migraine prevention."
    ],
    'ms_nutrition_support': [
        "Support multiple sclerosis (MS) management with a diet rich in anti-inflammatory foods, omega-3s, antioxidants, vitamin D, B vitamins, and nutrient-dense options like fatty fish, berries, leafy greens, and fortified foods.",
        "Consider the Swank diet, Mediterranean diet, or Wahls Protocol to support brain health, immune function, and overall well-being in individuals with multiple sclerosis."
    ],
    'heart_failure_diet_recommendations': [
        "Follow heart failure dietary recommendations that include limiting sodium, managing fluid intake, balancing potassium and magnesium, restricting alcohol and caffeine, and focusing on heart-healthy foods like fruits, vegetables, lean proteins, and whole grains.",
        "Monitor daily fluid intake, sodium levels, and portion sizes while incorporating heart-healthy cooking methods, such as steaming and baking, to support heart failure management and overall cardiovascular health."
    ],
    'rheumatoid_arthritis_diet_management': [
        "Manage rheumatoid arthritis symptoms with an anti-inflammatory diet rich in omega-3s, antioxidants, phytochemicals, and foods like fatty fish, olive oil, nuts, seeds, fruits, vegetables, and whole grains.",
        "Consider the Mediterranean diet, vegetarian or vegan options, and eliminating potential trigger foods to reduce inflammation, joint pain, and disease activity in rheumatoid arthritis."
    ],
    'parkinsons_nutrition_support': [
        "Support Parkinson's disease management with a diet rich in antioxidants, omega-3s, vitamins B6 and B12, folate, magnesium, and foods like leafy greens, berries, fish, nuts, seeds, and whole grains.",
        "Consider the Mediterranean diet, DASH diet, or modified Atkins diet for potential benefits in Parkinson's disease management, neuroprotection, and overall well-being."
    ],
    'type_2_diabetes_diet_considerations': [
        "Manage type 2 diabetes with a balanced diet that includes low-glycemic carbohydrates, fiber-rich foods, lean proteins, healthy fats, portion control, and blood sugar monitoring to support glucose control and overall health.",
        "Choose foods like whole grains, legumes, non-starchy vegetables, lean meats, nuts, seeds, and fruits in moderation while limiting added sugars, refined carbs, saturated fats, and high-calorie snacks."
    ],
    'asthma_diet_management': [
        "Manage asthma symptoms with an anti-inflammatory diet rich in omega-3s, vitamin D, antioxidants, and foods like fatty fish, fruits, vegetables, nuts, seeds, and whole grains to support lung health and immune function.",
        "Incorporate asthma-friendly foods such as apples, oranges, carrots, spinach, almonds, and flaxseeds into your diet while avoiding potential triggers like sulfites, preservatives, and allergens."
    ],
    'ncgs_gluten_free_diet_avoided_foods': [
        "Avoid gluten-free diet pitfalls for non-celiac gluten sensitivity (NCGS) by steering clear of gluten-containing grains, cross-contaminated foods, processed gluten-free products, and hidden sources of gluten like sauces and seasonings.",
        "Choose naturally gluten-free options and certified gluten-free products while being mindful of potential gluten exposures from shared cooking surfaces, utensils, and restaurant meals in a gluten-free diet for NCGS."
    ],
    'alzheimers_nutrition_support': [
        "Support Alzheimer's disease management with a brain-healthy diet rich in antioxidants, omega-3s, vitamins E and B12, and foods like fatty fish, berries, nuts, seeds, leafy greens, and whole grains.",
        "Consider the MIND diet, Mediterranean diet, or DASH diet for potential cognitive benefits, neuroprotection, and overall well-being in Alzheimer's disease prevention and management."
    ],
    'high_cholesterol_diet_recommendations': [
        "Follow dietary recommendations for high cholesterol by limiting saturated fats, trans fats, cholesterol-rich foods, and dietary cholesterol while focusing on fiber-rich foods, plant sterols, and heart-healthy options like fruits, vegetables, whole grains, and lean proteins.",
        "Incorporate cholesterol-lowering foods such as oats, barley, legumes, almonds, olive oil, fatty fish, and avocado into your diet while avoiding fried foods, processed snacks, and excessive sugars."
    ],
    'ibd_diet_management': [
        "Manage inflammatory bowel disease (IBD) symptoms with a personalized diet that may include low-residue foods, specific carbohydrate diet (SCD), gluten-free options, probiotics, and foods that support gut health and reduce inflammation.",
        "Consult with a healthcare professional or registered dietitian to tailor an IBD diet plan that addresses individual triggers, nutritional deficiencies, and promotes gut healing and symptom management."
    ],
    'epilepsy_nutrition_support': [
        "Support epilepsy management with a ketogenic diet, modified Atkins diet, or low-glycemic index diet that emphasizes healthy fats, adequate protein, and controlled carbohydrates to potentially reduce seizures and improve seizure control.",
        "Work with a healthcare team to implement and monitor nutritional therapies for epilepsy, including specific ratios of fats, proteins, and carbs, while ensuring nutrient adequacy and overall health."
    ],
    'gout_friendly_diet_avoided_foods': [
        "Avoid high-purine foods like organ meats, shellfish, red meat, beer, sugary beverages, and high-fructose corn syrup in a gout-friendly diet to reduce uric acid levels and minimize gout attacks.",
        "Choose low-purine foods such as low-fat dairy, fruits, vegetables, whole grains, plant proteins, and plenty of water while limiting alcohol, sugary snacks, and processed foods in gout management."
    ],
    'endometriosis_diet_management': [
        "Manage endometriosis symptoms with an anti-inflammatory diet rich in omega-3s, antioxidants, fiber, fruits, vegetables, whole grains, and plant-based proteins to reduce inflammation, pain, and hormonal imbalances.",
        "Consider the endometriosis diet, Mediterranean diet, or plant-based eating for potential benefits in endometriosis management, hormonal regulation, and overall well-being."
    ],
    'ckd_nutrition_support': [
        "Support chronic kidney disease (CKD) management with a kidney-friendly diet that includes controlled protein, phosphorus, potassium, sodium, and fluid intake while focusing on nutrient-dense foods, plant-based proteins, and portion control.",
        "Work with a renal dietitian to create an individualized CKD meal plan that addresses nutritional needs, avoids kidney stressors, and supports kidney function, electrolyte balance, and overall health."
    ],
    'hypothyroidism_diet_considerations': [
        "Consider dietary considerations for hypothyroidism such as adequate iodine intake, selenium-rich foods, balanced nutrients, and thyroid-supporting foods like seaweed, Brazil nuts, dairy, lean meats, and whole grains.",
        "Avoid goitrogenic foods in excess and maintain a balanced diet that supports thyroid function, metabolism, and overall well-being in hypothyroidism management."
    ],
    'eczema_diet_management': [
        "Manage eczema symptoms with an anti-inflammatory diet rich in omega-3s, antioxidants, vitamin E, zinc, and foods like fatty fish, flaxseeds, walnuts, avocados, green tea, and colorful fruits and vegetables.",
        "Consider the eczema diet, elimination diet, or Mediterranean-style eating for potential benefits in eczema management, skin health, and immune support."
    ],
    'chronic_pain_nutrition_support': [
        "Support chronic pain management with an anti-inflammatory diet rich in omega-3s, antioxidants, vitamins D and E, magnesium, and foods like fatty fish, nuts, seeds, leafy greens, berries, and whole grains.",
        "Incorporate pain-relieving foods such as turmeric, ginger, cherries, garlic, and green tea into your diet while reducing pro-inflammatory foods, sugars, refined carbs, and processed snacks for pain relief and overall wellness."
    ],
    'low_fodmap_avoided_foods': [
        "Avoid high-FODMAP foods like onions, garlic, certain fruits, legumes, wheat, and dairy in a low-FODMAP diet for digestive issues to reduce bloating, gas, and abdominal discomfort.",
        "Choose low-FODMAP alternatives such as green beans, carrots, potatoes, rice, lactose-free dairy, gluten-free grains, and non-fermentable sweeteners while following a structured elimination and reintroduction plan."
    ],
    'pcos_diet_management': [
        "Manage PCOS symptoms with a balanced diet that includes low-glycemic index foods, lean proteins, healthy fats, fiber, and nutrient-rich options like vegetables, fruits, whole grains, and plant-based proteins.",
        "Incorporate PCOS-friendly foods such as quinoa, lentils, nuts, seeds, avocado, salmon, and leafy greens while limiting sugars, refined carbs, saturated fats, and processed snacks for hormone balance and metabolic support."
    ],
    'sleep_disorders_nutrition_support': [
        "Support sleep disorders with a balanced diet that includes tryptophan-rich foods, magnesium, B vitamins, melatonin-supporting foods, and sleep-promoting options like turkey, bananas, almonds, oats, and herbal teas.",
        "Consider lifestyle changes, meal timing, relaxation techniques, and sleep hygiene practices along with a nutrient-rich diet to improve sleep quality, duration, and overall sleep health."
    ],
    'hypertension_heart_disease_diet_recommendations': [
        "Follow dietary recommendations for hypertension and heart disease by focusing on heart-healthy foods like fruits, vegetables, whole grains, lean proteins, low-fat dairy, and foods low in saturated fats, cholesterol, and sodium.",
        "Choose heart-healthy cooking methods, limit added sugars and salt, monitor portion sizes, and prioritize nutrient-dense options for blood pressure control, cholesterol management, and overall cardiovascular health."
    ],
    'migraines_diet_management': [
        "Manage migraines with a diet that avoids common triggers like aged cheese, processed meats, alcohol, caffeine, chocolate, and MSG while emphasizing hydration, balanced meals, regular sleep, and stress management.",
        "Identify and eliminate migraine triggers while incorporating migraine-friendly foods such as magnesium-rich foods, omega-3s, ginger, leafy greens, and whole grains for potential symptom relief and prevention."
    ],
    'adhd_nutrition_support': [
        "Support ADHD management with a balanced diet that includes omega-3 fatty acids, protein-rich foods, complex carbohydrates, vitamins, minerals, and foods that support brain health and neurotransmitter function.",
        "Consider ADHD-friendly foods such as salmon, walnuts, eggs, whole grains, colorful fruits and vegetables, and nutrient-dense snacks while reducing sugar, artificial additives, processed foods, and allergens."
    ],
    'anti_inflammatory_avoided_foods': [
        "Avoid pro-inflammatory foods like refined sugars, processed snacks, fried foods, trans fats, excessive omega-6 fats, and artificial additives in an anti-inflammatory diet to reduce inflammation and support overall health.",
        "Choose anti-inflammatory alternatives such as olive oil, fatty fish, nuts, seeds, berries, turmeric, green tea, and colorful fruits and vegetables while prioritizing whole foods, plant-based options, and mindful eating habits."
    ],
    'anxiety_disorders_diet_management': [
        "Manage anxiety disorders with a balanced diet that includes mood-stabilizing foods, omega-3s, magnesium, B vitamins, antioxidants, and foods that support gut-brain health and neurotransmitter balance.",
        "Incorporate anxiety-reducing foods such as complex carbohydrates, lean proteins, leafy greens, bananas, nuts, seeds, and probiotic-rich foods while limiting caffeine, alcohol, sugars, and processed snacks for emotional well-being."
    ],
    'autoimmune_thyroid_nutrition_support': [
        "Support autoimmune thyroid disorders with an anti-inflammatory diet that includes iodine-rich foods, selenium, zinc, B vitamins, antioxidants, and foods that support thyroid function and immune balance.",
        "Consider the autoimmune protocol (AIP), Mediterranean diet, or gluten-free eating for potential benefits in autoimmune thyroid management, symptom relief, and overall wellness."
    ],
    'chronic_fatigue_syndrome_diet_considerations': [
        "Consider dietary considerations for chronic fatigue syndrome such as balanced nutrition, hydration, electrolyte balance, nutrient-dense foods, and foods that support energy production, immune function, and adrenal health.",
        "Avoid potential triggers like caffeine, sugars, processed foods, and allergens while incorporating energy-boosting foods such as whole grains, lean proteins, fruits, vegetables, nuts, and seeds for symptom management and improved well-being."
    ],
    'allergies_diet_management': [
        "Manage allergies with an elimination diet, allergy-specific diet, or avoidance of trigger foods like peanuts, tree nuts, dairy, eggs, soy, wheat, fish, shellfish, and other allergens while focusing on safe, allergen-free alternatives.",
        "Read labels, practice food safety, carry medications or epinephrine as needed, and work with healthcare providers and allergists to identify and manage food allergies effectively through dietary strategies and lifestyle adjustments."
    ],
    'bipolar_disorder_nutrition_support': [
        "Support bipolar disorder management with a balanced diet that includes omega-3s, antioxidants, B vitamins, magnesium, zinc, and mood-stabilizing foods like fatty fish, leafy greens, nuts, seeds, whole grains, and lean proteins.",
        "Consider nutritional therapies, omega-3 supplementation, and dietary interventions alongside medication and therapy for potential benefits in mood regulation, symptom management, and overall well-being in bipolar disorder."
    ],
    'low_histamine_avoided_foods': [
        "Avoid high-histamine foods like aged cheeses, fermented foods, cured meats, certain fruits and vegetables, alcohol, and leftovers in a low-histamine diet for histamine intolerance to reduce allergic-like reactions and symptoms.",
        "Choose fresh foods, low-histamine alternatives, and histamine-reducing cooking methods while being mindful of individual triggers, histamine levels in foods, and potential histamine-liberating factors for symptom relief and management."
    ],
    'chronic_migraines_diet_management': [
        "Manage chronic migraines with a diet that avoids common triggers like caffeine, alcohol, chocolate, aged cheeses, processed meats, MSG, artificial additives, and high-tyramine foods while prioritizing hydration, balanced meals, and stress management.",
        "Identify and eliminate migraine triggers while incorporating potential migraine-preventive foods such as magnesium-rich foods, omega-3s, ginger, leafy greens, and whole grains for symptom relief and prevention."
    ],
    'thyroid_disorders_nutrition_support': [
        "Support thyroid disorders with a balanced diet that includes iodine, selenium, zinc, vitamin D, B vitamins, antioxidants, and foods that support thyroid function, hormone balance, and immune health.",
        "Consider thyroid-friendly foods such as seaweed, Brazil nuts, lean proteins, whole grains, fruits, vegetables, and probiotic-rich foods while avoiding excessive goitrogens, refined sugars, and processed foods for thyroid support and overall well-being."
    ],
    'fibromyalgia_diet_recommendations': [
        "Follow fibromyalgia diet recommendations that include anti-inflammatory foods, omega-3s, antioxidants, magnesium, and nutrient-dense options like fatty fish, berries, leafy greens, nuts, seeds, and whole grains.",
        "Consider the Mediterranean diet, low-FODMAP diet, or elimination diet for potential benefits in fibromyalgia symptom management, pain relief, and overall quality of life."
    ],
    'adhd_children_diet_management': [
        "Support ADHD management in children with a balanced diet that includes omega-3s, protein, complex carbohydrates, vitamins, minerals, and foods that support brain development, focus, and behavioral regulation.",
        "Incorporate ADHD-friendly foods such as salmon, eggs, whole grains, colorful fruits and vegetables, nuts, seeds, and nutrient-rich snacks while limiting sugars, artificial additives, processed foods, and allergens for optimal cognitive function and well-being."
    ],
    'ibs_constipation_nutrition_support': [
        "Support IBS with constipation management through dietary strategies such as increasing fiber intake gradually, staying hydrated, incorporating soluble fiber sources, and including probiotic-rich foods for gut health and regularity.",
        "Choose constipation-relieving foods such as prunes, figs, psyllium, flaxseeds, oats, beans, and fruits while avoiding trigger foods, excessive dairy, low-fiber options, and dehydration in IBS with constipation management."
    ],
    'low_sugar_avoided_foods': [
        "Avoid high-sugar foods and beverages like sugary snacks, sodas, candies, desserts, and processed foods in a low-sugar diet for insulin resistance to stabilize blood sugar levels, improve insulin sensitivity, and support metabolic health.",
        "Choose low-glycemic index foods, whole grains, fiber-rich options, protein sources, healthy fats, and natural sweeteners in moderation while monitoring carbohydrate intake and blood glucose responses for insulin resistance management."
    ],
    'chronic_pain_diet_management': [
        "Manage chronic pain with an anti-inflammatory diet that includes omega-3s, antioxidants, vitamins, minerals, and foods like fatty fish, nuts, seeds, leafy greens, berries, and whole grains for pain relief and overall well-being.",
        "Incorporate pain-modulating foods such as turmeric, ginger, garlic, cherries, and green tea into your diet while reducing pro-inflammatory foods, sugars, refined carbs, and processed snacks for chronic pain management and improved quality of life."
    ],
    'postpartum_depression_nutrition_support': [
        "Support postpartum depression management with a balanced diet that includes mood-boosting foods, omega-3s, B vitamins, vitamin D, iron, magnesium, and nutrient-dense options like fish, lean meats, eggs, leafy greens, and legumes.",
        "Incorporate postpartum-friendly foods such as salmon, eggs, fortified cereals, spinach, lentils, chickpeas, and citrus fruits while staying hydrated, prioritizing self-care, and seeking support from healthcare providers for postpartum well-being."
    ],
    'anxiety_disorders_diet_considerations': [
        "Consider dietary considerations for anxiety disorders such as balancing blood sugar levels, incorporating calming foods, reducing caffeine and alcohol, and choosing nutrient-rich options for mood stabilization and stress management.",
        "Avoid anxiety-triggering foods like excessive sugars, refined carbs, caffeine, alcohol, and processed snacks while incorporating anxiety-reducing foods such as complex carbs, lean proteins, healthy fats, and magnesium-rich choices for emotional well-being."
    ],
    'chronic_migraines_nutrition_support': [
        "Support chronic migraines with a diet that avoids common triggers like caffeine, alcohol, chocolate, aged cheeses, processed meats, MSG, artificial additives, and high-tyramine foods while prioritizing hydration, balanced meals, and stress management.",
        "Identify and eliminate migraine triggers while incorporating potential migraine-preventive foods such as magnesium-rich foods, omega-3s, ginger, leafy greens, and whole grains for symptom relief and prevention."
    ],
    'low_oxalate_avoided_foods': [
        "Avoid high-oxalate foods like spinach, beets, nuts, chocolate, tea, and certain fruits in a low-oxalate diet for kidney stones to reduce oxalate levels, support kidney health, and prevent stone formation.",
        "Choose low-oxalate alternatives such as apples, pears, cauliflower, cucumbers, white rice, lean proteins, and dairy products while maintaining hydration, balanced nutrition, and regular kidney stone screenings for optimal kidney stone management."
    ],
    'seasonal_allergies_diet_management': [
        "Manage seasonal allergies with an anti-inflammatory diet that includes omega-3s, antioxidants, vitamin C, quercetin, and foods like citrus fruits, berries, onions, garlic, leafy greens, and green tea for allergy relief and immune support.",
        "Incorporate allergy-soothing foods such as local honey, probiotics, ginger, turmeric, and spicy foods while avoiding allergenic triggers, processed foods, excessive sugars, and potential histamine-releasing foods during allergy seasons."
    ],
    'depression_nutrition_support': [
        "Support depression management with a nutrient-rich diet that includes mood-boosting foods, omega-3s, B vitamins, vitamin D, magnesium, and serotonin-supporting options like fish, eggs, dairy, leafy greens, and whole grains.",
        "Consider the DASH diet, Mediterranean diet, or nutrient-focused eating plans for potential benefits in depression symptom relief, mood stabilization, and overall well-being."
    ],
    'bipolar_disorder_diet_recommendations': [
        "Follow bipolar disorder diet recommendations that include omega-3s, antioxidants, B vitamins, magnesium, zinc, mood-stabilizing foods like fatty fish, nuts, seeds, leafy greens, and whole grains for mood regulation and overall wellness.",
        "Incorporate nutrient-dense foods, regular meals, hydration, and balanced nutrition alongside medication and therapy for potential benefits in bipolar disorder management, symptom stability, and improved quality of life."
    ],
    'insomnia_diet_management': [
        "Manage insomnia symptoms with a sleep-supportive diet that includes tryptophan, magnesium, melatonin precursors, B vitamins, and foods like turkey, bananas, almonds, oats, and herbal teas for improved sleep quality and duration.",
        "Avoid caffeine, heavy meals, alcohol, and stimulating foods close to bedtime while incorporating relaxation techniques, consistent sleep schedules, and sleep-promoting rituals for better sleep hygiene and insomnia management."
    ],
    'anxiety_nutrition_support': [
        "Support anxiety management with a balanced diet that includes calming foods, omega-3s, magnesium, B vitamins, antioxidants, and foods that support neurotransmitter balance, gut health, and stress resilience.",
        "Incorporate anxiety-soothing foods such as complex carbs, lean proteins, leafy greens, bananas, nuts, seeds, and probiotic-rich options while avoiding triggers like caffeine, sugars, alcohol, and processed snacks for emotional well-being."
    ],
    'adhd_children_nutrition_support': [
        "Support ADHD management in children with a balanced diet that includes omega-3s, protein, complex carbohydrates, vitamins, minerals, and foods that support brain development, focus, and behavioral regulation.",
        "Incorporate ADHD-friendly foods such as salmon, walnuts, eggs, whole grains, colorful fruits and vegetables, and nutrient-dense snacks while limiting sugars, artificial additives, processed foods, and allergens for optimal cognitive function and well-being."
    ],
    'chronic_migraines_diet_management': [
        "Manage chronic migraines with a diet that avoids common triggers like caffeine, alcohol, chocolate, aged cheeses, processed meats, MSG, artificial additives, and high-tyramine foods while prioritizing hydration, balanced meals, and stress management.",
        "Identify and eliminate migraine triggers while incorporating potential migraine-preventive foods such as magnesium-rich foods, omega-3s, ginger, leafy greens, and whole grains for symptom relief and prevention."
    ],
    'ibs_diarrhea_diet_management': [
        "Manage IBS with diarrhea symptoms through dietary strategies such as low-FODMAP options, soluble fiber sources, probiotics, hydration, and gut-friendly foods for symptom relief and digestive comfort.",
        "Choose diarrhea-reducing foods such as bananas, rice, applesauce, toast, potatoes, low-lactose dairy, lean proteins, and herbal teas while avoiding triggers, excessive fats, spicy foods, and irritants in IBS diarrhea management."
    ],
    'insulin_resistance_nutrition_support': [
        "Support insulin resistance management with a balanced diet that includes low-glycemic index foods, fiber-rich options, lean proteins, healthy fats, portion control, and blood sugar monitoring to improve insulin sensitivity and metabolic health.",
        "Incorporate insulin-friendly foods such as whole grains, legumes, non-starchy vegetables, lean meats, nuts, seeds, and fruits in moderation while limiting added sugars, refined carbs, saturated fats, and high-calorie snacks."
    ],
    'crohns_disease_nutrition_support': [
        "Support Crohn's disease management with a personalized diet that may include low-residue foods, specific carbohydrate diet (SCD), gluten-free options, probiotics, and foods that support gut healing and reduce inflammation.",
        "Consult with a healthcare professional or registered dietitian to tailor a Crohn's disease diet plan that addresses individual triggers, nutritional deficiencies, and promotes gut healing and symptom management."
    ],
    'anxiety_disorders_diet_recommendations': [
        "Follow dietary recommendations for anxiety disorders by incorporating mood-stabilizing foods, omega-3s, magnesium, B vitamins, antioxidants, and foods that support brain-gut health, neurotransmitter balance, and stress resilience.",
        "Choose anxiety-reducing foods such as complex carbs, lean proteins, leafy greens, bananas, nuts, seeds, and probiotic-rich options while avoiding triggers like caffeine, sugars, alcohol, and processed snacks for emotional well-being."
    ],
    'psoriasis_diet_impact': [
        "Understand how diet can impact psoriasis by focusing on anti-inflammatory foods, omega-3s, antioxidants, vitamin D, and foods that support skin health, immune function, and gut balance.",
        "Consider dietary adjustments, hydration, stress management, and lifestyle changes alongside medical treatments for potential benefits in psoriasis management, symptom relief, and overall well-being."
    ],
    'lupus_symptom_management': [
        "Manage lupus symptoms with an anti-inflammatory diet that includes omega-3s, antioxidants, vitamin D, and foods like fatty fish, berries, leafy greens, nuts, seeds, and whole grains for potential benefits in immune balance and symptom relief.",
        "Incorporate lupus-friendly foods such as turmeric, ginger, garlic, legumes, colorful vegetables, and lean proteins while avoiding potential triggers, processed foods, excessive sugars, and allergens for lupus symptom management and overall health."
    ],
    'gout_symptom_exacerbating_foods': [
        "Identify and avoid gout symptom-exacerbating foods like high-purine options, organ meats, shellfish, red meat, beer, sugary beverages, and high-fructose corn syrup to reduce uric acid levels and minimize gout attacks.",
        "Choose low-purine foods such as low-fat dairy, fruits, vegetables, whole grains, plant proteins, and plenty of water while limiting alcohol, sugary snacks, and processed foods in gout management."
    ],
    'interstitial_cystitis_diet_management': [
        "Manage interstitial cystitis symptoms with a bladder-friendly diet that includes low-acid, low-oxalate, low-caffeine, and low-irritant foods to reduce bladder irritation, pain, and urinary discomfort.",
        "Incorporate IC-friendly foods such as water, herbal teas, non-citrus fruits, rice, pasta, lean proteins, and cooked vegetables while avoiding triggers like caffeine, alcohol, spicy foods, artificial sweeteners, and acidic foods in interstitial cystitis management."
    ],
    'ckd_diabetes_diet_considerations': [
        "Consider dietary considerations for chronic kidney disease (CKD) and diabetes such as controlled protein, phosphorus, potassium, sodium, fluid intake, blood sugar monitoring, and nutrient-dense foods to support kidney and metabolic health.",
        "Work with healthcare providers to create an individualized CKD and diabetes meal plan that addresses nutritional needs, avoids kidney stressors, manages blood sugar levels, and promotes overall well-being."
    ],
    'anxiety_panic_disorders_nutrition_support': [
        "Support anxiety and panic disorders with a balanced diet that includes calming foods, omega-3s, magnesium, B vitamins, antioxidants, and gut-friendly options for mood stabilization, stress resilience, and emotional well-being.",
        "Incorporate anxiety-reducing foods such as complex carbs, lean proteins, leafy greens, bananas, nuts, seeds, and probiotic-rich choices while avoiding triggers like caffeine, sugars, alcohol, and processed snacks for anxiety and panic disorder management."
    ],
    'liver_cirrhosis_diet_tips': [
        "Manage liver cirrhosis with a liver-friendly diet that includes reduced sodium, balanced protein, limited fats, hydration, vitamins, minerals, and foods that support liver health, detoxification, and overall well-being.",
        "Follow dietary guidelines, portion control, and meal planning strategies to avoid liver stress, fluid retention, nutrient imbalances, and complications while supporting liver function and symptom management in cirrhosis."
    ],
    'rls_symptom_management': [
        "Manage restless leg syndrome (RLS) symptoms with lifestyle modifications, stress reduction techniques, adequate sleep, iron-rich foods, magnesium, B vitamins, and foods that support muscle relaxation and nerve function.",
        "Avoid stimulants, excessive caffeine, heavy meals, and late-night eating while incorporating RLS-friendly foods such as bananas, spinach, nuts, seeds, whole grains, and hydration for symptom relief and improved sleep quality."
    ],
    'chronic_sinusitis_nutrition_support': [
        "Support chronic sinusitis management with an anti-inflammatory diet that includes omega-3s, antioxidants, vitamin C, vitamin D, and foods like citrus fruits, berries, leafy greens, nuts, seeds, and lean proteins for immune support and symptom relief.",
        "Incorporate sinusitis-friendly foods such as garlic, onions, turmeric, ginger, spicy foods, and warm liquids while staying hydrated, avoiding potential triggers, and managing underlying conditions for sinusitis management and respiratory health."
    ],
    'low_tyramine_avoided_foods': [
        "Avoid high-tyramine foods like aged cheeses, cured meats, fermented foods, certain fruits, and alcohol in a low-tyramine diet for migraines to reduce migraine triggers, vasodilation, and potential headache episodes.",
        "Choose low-tyramine alternatives such as fresh fruits, vegetables, poultry, fish, grains, and dairy while practicing safe food handling, storage, and preparation methods in low-tyramine meal planning for migraine prevention and management."
    ],
    'fibroids_diet_management': [
        "Manage fibroids with a balanced diet that includes anti-inflammatory foods, fiber, vitamins, minerals, antioxidants, and foods like leafy greens, cruciferous vegetables, berries, legumes, and whole grains for potential symptom relief and hormonal balance.",
        "Consider dietary adjustments, weight management, stress reduction, and lifestyle changes alongside medical treatments for fibroid management, symptom control, and overall well-being."
    ],
    'osteoarthritis_nutrition_support': [
        "Support osteoarthritis management with an anti-inflammatory diet that includes omega-3s, antioxidants, vitamin D, calcium, magnesium, and foods like fatty fish, berries, leafy greens, nuts, seeds, and low-fat dairy for joint health and pain relief.",
        "Incorporate osteoarthritis-friendly foods such as turmeric, ginger, garlic, olive oil, whole grains, lean proteins, and colorful vegetables while avoiding pro-inflammatory foods, excessive sugars, and unhealthy fats for symptom management and mobility support."
    ],
    'fatty_liver_disease_diet_considerations': [
        "Consider dietary considerations for fatty liver disease such as weight management, balanced nutrition, reduced sugars, limited fats, increased fiber, vitamins, minerals, and liver-supporting foods for liver health and metabolic balance.",
        "Follow a fatty liver diet plan that includes whole foods, plant-based options, lean proteins, low-glycemic index choices, and portion control while avoiding alcohol, high-fructose foods, processed snacks, and excessive calorie intake for fatty liver disease management."
    ],
    'adhd_adults_nutrition_support': [
        "Support ADHD management in adults with a balanced diet that includes omega-3s, protein, complex carbohydrates, vitamins, minerals, and foods that support brain function, focus, and cognitive performance.",
        "Incorporate ADHD-friendly foods such as fatty fish, nuts, seeds, whole grains, colorful fruits and vegetables, and nutrient-dense snacks while minimizing sugars, artificial additives, processed foods, and allergens for optimal adult ADHD symptom management and well-being."
    ],
    'chronic_fatigue_syndrome_diet_management': [
        "Manage chronic fatigue syndrome symptoms with a balanced diet that includes energy-boosting foods, nutrient-dense options, hydration, electrolyte balance, and foods that support mitochondrial function and immune health.",
        "Avoid potential triggers like caffeine, sugars, processed foods, and allergens while incorporating energy-enhancing foods such as whole grains, lean proteins, fruits, vegetables, nuts, seeds, and probiotics for symptom relief and improved quality of life."
    ],
    'diverticulitis_nutrition_support': [
        "Support diverticulitis management with a low-fiber or clear liquid diet during acute episodes, followed by gradual fiber reintroduction, hydration, gut-friendly foods, and digestive support for symptom relief and gut healing.",
        "Incorporate diverticulitis-friendly foods such as low-residue options, cooked vegetables, fruits without seeds, lean proteins, yogurt, broth, and probiotic-rich foods while avoiding triggers, excessive fats, spicy foods, and high-fiber items during diverticulitis flare-ups and recovery."
    ],
    'hypertension_kidney_disease_diet_recommendations': [
        "Follow dietary recommendations for hypertension and kidney disease by focusing on low-sodium, controlled protein, phosphorus, potassium, fluid intake, and nutrient-dense options that support heart and kidney health.",
        "Work with healthcare providers and renal dietitians to create an individualized meal plan that addresses blood pressure control, kidney function, electrolyte balance, and overall nutritional needs in hypertension and kidney disease management."
    ],
    'ocd_symptom_management': [
        "Manage obsessive-compulsive disorder (OCD) symptoms with a balanced diet that includes mood-stabilizing foods, omega-3s, magnesium, B vitamins, antioxidants, and foods that support brain health, neurotransmitter balance, and emotional regulation.",
        "Incorporate OCD-friendly foods such as complex carbs, lean proteins, leafy greens, bananas, nuts, seeds, and probiotic-rich options while reducing anxiety triggers, caffeine, sugars, and processed snacks for improved OCD symptom management and well-being."
    ],
    'fibromyalgia_pain_nutrition_support': [
        "Support fibromyalgia pain management with an anti-inflammatory diet that includes omega-3s, antioxidants, magnesium, B vitamins, and foods like fatty fish, berries, leafy greens, nuts, seeds, and whole grains for potential symptom relief.",
        "Incorporate pain-modulating foods such as turmeric, ginger, garlic, cherries, and green tea while avoiding pro-inflammatory triggers, excessive sugars, refined carbs, and processed snacks for fibromyalgia pain management and improved quality of life."
    ],
    'rheumatoid_arthritis_nutrition_support': [
        "Support rheumatoid arthritis management with an anti-inflammatory diet that includes omega-3s, antioxidants, vitamin D, calcium, magnesium, and foods like fatty fish, berries, leafy greens, nuts, seeds, and whole grains for joint health and symptom relief.",
        "Incorporate arthritis-friendly foods such as turmeric, ginger, garlic, olive oil, whole grains, lean proteins, and colorful vegetables while avoiding pro-inflammatory triggers, excessive sugars, and unhealthy fats for rheumatoid arthritis symptom management and overall well-being."
    ],
    'gastroparesis_diet_considerations': [
        "Consider dietary considerations for gastroparesis such as small, frequent meals, low-fiber options, soft foods, liquid nutrition, balanced meals, and foods that support digestion, nutrient absorption, and gastric emptying.",
        "Follow a gastroparesis-friendly diet plan that includes pureed foods, well-cooked vegetables, lean proteins, low-fat options, and portion control while avoiding high-fat, high-fiber, spicy, and gas-producing foods for gastroparesis symptom management and digestive comfort."
    ],
    'menopause_symptom_management': [
        "Manage menopause symptoms with a balanced diet that includes hormone-supporting foods, calcium, vitamin D, antioxidants, omega-3s, and foods that support bone health, heart health, and hormonal balance.",
        "Incorporate menopause-friendly foods such as soy products, flaxseeds, whole grains, leafy greens, fruits, nuts, and seeds while minimizing caffeine, alcohol, sugars, and processed snacks for menopause symptom relief and overall well-being."
    ],
    'fibromyalgia_fatigue_nutrition_support': [
        "Support fibromyalgia fatigue management with an energy-boosting diet that includes nutrient-dense foods, hydration, electrolyte balance, B vitamins, iron, and foods that support mitochondrial function and cellular energy production.",
        "Incorporate fatigue-fighting foods such as whole grains, lean proteins, fruits, vegetables, nuts, seeds, and healthy fats while avoiding energy-draining triggers, excessive sugars, caffeine, and processed foods for fibromyalgia fatigue relief and improved daily functioning."
    ],
    'hypoglycemia_diet_recommendations': [
        "Follow hypoglycemia diet recommendations by focusing on balanced meals, regular snacks, controlled sugars, complex carbs, proteins, healthy fats, and foods that support stable blood sugar levels, energy, and metabolic balance.",
        "Choose hypoglycemia-friendly foods such as whole grains, fruits, vegetables, lean proteins, nuts, seeds, and low-glycemic index options while avoiding sugary drinks, candies, refined carbs, and long periods without eating for hypoglycemia management and well-being."
    ],
    'diabetes_dit_recommendation':[
        "To manage diabetes through diet, focus on balanced meals with controlled carbohydrate intake, healthy fats, and lean proteins. Opt for whole foods like fruits, vegetables, nuts, and lean meats while avoiding sugary foods and beverages. Stay hydrated, eat regular meals, and seek personalized advice from healthcare professionals for effective management.",
        "When it comes to managing diabetes through diet, the key is to focus on balanced meals that include controlled amounts of carbohydrates, healthy fats, and lean proteins. Incorporate whole foods like fruits, vegetables, nuts, and lean meats into your diet while avoiding sugary treats and beverages. Remember to stay well-hydrated, eat regular meals, and consult with healthcare professionals for personalized dietary advice tailored to your diabetes management needs."
    ],
    'important_vitamin_K':[
    
        "Vitamin K plays a crucial role in maintaining optimal health, especially in blood clotting and bone health. Foods rich in vitamin K include leafy greens like spinach, kale, and Swiss chard, as well as broccoli, Brussels sprouts, and green beans. Additionally, certain oils like soybean oil and canola oil also provide vitamin K. Incorporating these foods into your diet can help ensure an adequate intake of vitamin K for overall well-being.",
        "Vitamin K is vital for maintaining good health, particularly in blood clotting and bone strength. It's found abundantly in leafy greens such as spinach, kale, and Swiss chard, as well as in broccoli, Brussels sprouts, and green beans. Certain oils like soybean and canola oil also contain significant amounts of vitamin K. Including these nutrient-rich foods in your diet can support your body's vitamin K needs, promoting overall well-being."
    ],
    'cardiovascular_health_diet_strategies':[
        "Dietary strategies for cardiovascular health typically include consuming a diet rich in fruits, vegetables, whole grains, lean proteins, and healthy fats like those found in fish and nuts. Limiting saturated fats, trans fats, sodium, and added sugars is also important. Additionally, managing portion sizes and monitoring cholesterol levels can contribute to cardiovascular health."
    ],
    'eczema_symptom_management':[
        'Yes, diet can have an impact on inflammatory skin conditions like eczema. Some foods may trigger eczema flare-ups in certain individuals, such as dairy, eggs, gluten, and certain nuts. Conversely, incorporating anti-inflammatory foods like fruits, vegetables, fish rich in omega-3 fatty acids, and foods high in antioxidants may help manage eczema symptoms for some people'
    ],
    'ckd_hypertension_diet_considerations':[
        "For individuals with chronic kidney disease (CKD) and hypertension, dietary considerations often involve reducing sodium intake to help manage blood pressure. Additionally, monitoring protein intake, phosphorus, and potassium levels is important in CKD management. A dietitian may recommend specific guidelines tailored to each individual\'s kidney function and overall health."
    ],
    'autoimmune_disorder_symptom_management':[
        "Certain diets like the autoimmune protocol (AIP) diet or specific carbohydrate diet (SCD) are designed to help manage symptoms of autoimmune disorders by focusing on eliminating potential trigger foods like grains, legumes, dairy, and processed foods. These diets prioritize nutrient-dense whole foods to support immune function and reduce inflammation."
    ],
    "anxiety_depression_symptom_management":[
        'Yes, diet can play a role in managing symptoms of anxiety and depression. Consuming a balanced diet rich in whole grains, lean proteins, fruits, vegetables, and healthy fats can support brain health and mood regulation. Incorporating foods high in omega-3 fatty acids, vitamins B and D, and magnesium may also have a positive impact on mental well-being.'
    ],
    "gi_disorders_nutrition_support":[
        'Nutrition can support the management of gastrointestinal disorders by focusing on dietary modifications that reduce symptoms such as bloating, gas, diarrhea, or constipation. This may involve identifying trigger foods, incorporating fiber-rich foods for digestive health, staying hydrated, and possibly following specific diets like the low-FODMAP diet for conditions like irritable bowel syndrome (IBS).'
    ],
    "adhd_symptom_management":[
        "Diet can potentially contribute to managing symptoms of ADHD. Some studies suggest that eliminating certain artificial additives, preservatives, and food colorings from the diet may benefit individuals with ADHD. Additionally, including nutrient-rich foods like fruits, vegetables, whole grains, and lean proteins may support cognitive function and overall well-being."
    ],
    "lactose_intolerance_diet_recommendations":[
        "Dietary recommendations for individuals with lactose intolerance involve avoiding or limiting dairy products that contain lactose. Instead, they can opt for lactose-free dairy alternatives or consume lactase enzyme supplements to aid in lactose digestion. Calcium-fortified non-dairy sources like almond milk, soy milk, and leafy greens can help meet calcium needs."
    ],
    "obesity_management_diet":[
        "Yes, there are recommended diets for managing obesity. It often involves reducing calorie intake, increasing physical activity, and focusing on nutrient-dense foods.",
    "Absolutely, managing obesity typically requires a balanced diet that includes plenty of fruits, vegetables, lean proteins, and whole grains while limiting added sugars and saturated fats."
    ],
    'gestational_dit_recommend':[
        
        """
        Therapeutic nutrition for a patient with gestational diabetes focuses on managing blood sugar levels while ensuring adequate nutrition for both the mother and the developing baby. Key elements include:

        1. Balanced Diet:
           - Carbohydrates: Distribute carbohydrate intake evenly throughout the day to avoid spikes in blood sugar. Choose complex carbohydrates with a low glycemic index (GI) such as whole grains, legumes, vegetables, and fruits.
           - Proteins: Include lean proteins like poultry, fish, tofu, and legumes to help stabilize blood sugar levels.
           - Fats: Incorporate healthy fats from sources like avocados, nuts, seeds, and olive oil. Avoid trans fats and limit saturated fats.

        2. Portion Control:
           - Small, Frequent Meals: Eating smaller, more frequent meals can help maintain stable blood sugar levels. Aim for three main meals and two to three snacks each day.
           - Controlled Portions: Pay attention to portion sizes, especially with carbohydrate-rich foods.

        3. Nutrient Timing:
           - Evening Snack: Including a small, balanced snack before bedtime can help prevent nighttime hypoglycemia and morning blood sugar spikes.

        4. Monitoring Blood Sugar:
           - Regular Testing: Monitor blood glucose levels as recommended by a healthcare provider to understand how different foods affect blood sugar and make necessary dietary adjustments.

        5. Hydration:
           - Adequate Water Intake: Ensure proper hydration by drinking plenty of water throughout the day. Avoid sugary beverages and limit caffeine intake.

        6. Individualized Plan:
           - Personalized Nutrition Plan: Work with a registered dietitian or healthcare provider to develop a personalized nutrition plan that meets individual needs and pregnancy requirements.

        7. Physical Activity:
           - Regular Exercise: Engage in regular, moderate physical activity, such as walking, swimming, or prenatal yoga, which can help improve insulin sensitivity and blood sugar control.

        An example of a daily meal plan might include:

        - Breakfast: Whole grain toast with avocado and a boiled egg, along with a small piece of fruit.
        - Mid-Morning Snack: A handful of nuts or a small yogurt.
        - Lunch: Grilled chicken salad with mixed greens, cherry tomatoes, cucumbers, a small portion of quinoa, and a vinaigrette dressing.
        - Afternoon Snack: Carrot sticks with hummus or a piece of fruit with a small amount of cheese.
        - Dinner: Baked salmon, steamed broccoli, and a small serving of brown rice or sweet potato.
        - Evening Snack: A small apple with a tablespoon of peanut butter.

        It's crucial to regularly consult with healthcare providers throughout pregnancy to ensure both maternal and fetal health while managing gestational diabetes.
        """
    ],
    'low_blood_pressure_diet_recommend':[
        'Incorporating more fluids, especially water, along with increasing salt intake slightly can help raise blood pressure. Consuming small, frequent meals that include nutrient-rich foods such as lean proteins, whole grains, fruits, and vegetables can also support blood pressure management. Avoiding large, heavy meals and alcohol can prevent blood pressure from dropping too much. Consulting with a healthcare provider for personalized advice is important, especially for individuals with underlying health conditions.'
    ],
    
}
word2vec_model = api.load("word2vec-google-news-300")
def calculate_similarity(sentence1, sentence2, word2vec_model):
    tokens1 = nltk.word_tokenize(sentence1.lower())
    tokens2 = nltk.word_tokenize(sentence2.lower())
    
    # Filter tokens that are not in the Word2Vec model
    tokens1 = [token for token in tokens1 if token in word2vec_model]
    tokens2 = [token for token in tokens2 if token in word2vec_model]

    if not tokens1 or not tokens2:
        return 0.0  # Return zero similarity if no common tokens
    
    vector1 = np.mean([word2vec_model[token] for token in tokens1], axis=0)
    vector2 = np.mean([word2vec_model[token] for token in tokens2], axis=0)
    return 1 - cosine(vector1, vector2)

def classify_intent_with_similarity(text, training_data, healthcare_advice, word2vec_model):
    max_similarity = 0
    best_intent = None

    for intent_text, intent_name in training_data:
        similarity_score = calculate_similarity(text, intent_text, word2vec_model)
        if similarity_score > max_similarity:
            max_similarity = similarity_score
            best_intent = intent_name

    return best_intent





def handle_user_input(user_input):
    if user_input.lower() == 'quit':
        return "Goodbye!"
    else:
        intent = classify_intent_with_similarity(user_input, training_data, healthcare_advice, word2vec_model)
        if intent in healthcare_advice:
            responses = healthcare_advice[intent]
            response = random.choice(responses)
        else:
            response = "I'm sorry, I couldn't understand your query. Can you please rephrase it?"
        return response


# Main loop for chatbot interaction
@app.route('/chatbot/<string:input_text>', methods=['GET'])
def chatbot(input_text):
    response = handle_user_input(input_text)
    return jsonify({'response': response})


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
