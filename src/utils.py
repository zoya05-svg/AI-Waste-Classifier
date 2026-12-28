# sample from: utils.py

import random

# --- Rule-Based/Template System for Optimization ---



RECYCLING_SUGGESTIONS = {
    "battery": {
        "reuse_idea": "Do not reuse spent disposable batteries; keep rechargeable ones only for compatible devices.",
        "eco_disposal": "Tape the terminals and drop batteries off at a designated battery or e-waste collection point.",
    },
    "biological": {
        "reuse_idea": "Convert safe organic/biological matter into compost to enrich soil for plants.",
        "eco_disposal": "Use municipal or community composting facilities rather than mixing with general landfill trash.",
    },
    "cardboard": {
        "reuse_idea": "Reuse clean, sturdy cardboard boxes for storage, shipping, or craft projects.",
        "eco_disposal": "Flatten boxes and place clean, dry cardboard in paper/cardboard recycling bins.",
    },
    "clothes": {
        "reuse_idea": "Repurpose worn clothes as cleaning cloths, dusters, or fabric for DIY/craft projects.",
        "eco_disposal": "Donate wearable garments or send damaged textiles to textile recycling programs.",
    },
    "glass": {
        "reuse_idea": "Wash and reuse glass jars or bottles for kitchen storage or planters.",
        "eco_disposal": "Place unbroken glass carefully in designated glass recycling bins without mixing with regular trash.",
    },
    "metal": {
        "reuse_idea": "Reuse clean metal containers or tins for organizers, pen stands, or small storage.",
        "eco_disposal": "Rinse metal cans/items and send them to metal recycling or local scrap collection.",
    },
    "organic": {
        "reuse_idea": "Turn food scraps and garden trimmings into compost to nourish soil.",
        "eco_disposal": "Dispose of organic waste in compost bins or dedicated wet/organic waste collection.",
    },
    "paper": {
        "reuse_idea": "Use blank sides of paper for rough notes, lists, or packing filler.",
        "eco_disposal": "Keep paper clean and dry and send it to paper recycling.",
    },
    "plastic": {
        "reuse_idea": "Reuse sturdy plastic bottles or containers for storage or gardening where safe.",
        "eco_disposal": "Rinse out food/liquid residue and send recyclable plastic to an authorized recycling center.",
    },
    "shoes": {
        "reuse_idea": "Clean and donate shoes that are still in good, wearable condition.",
        "eco_disposal": "Take worn-out shoes to footwear recycling/take-back programs or dispose of as non-recyclable footwear waste.",
    },
    "trash": {
        "reuse_idea": "Check if any part of the item can be separated and reused or recycled before throwing it away.",
        "eco_disposal": "Place mixed or non-recyclable waste securely inside a closed general/dry-waste bin.",
    },
}


def get_ai_suggestions(waste_class: str) -> dict:
    """
    Returns reuse and disposal suggestions for any predicted waste class.
    """
    if not waste_class:
        return {
            "reuse_idea": "No item detected yet. Hold an item inside the box or upload an image.",
            "eco_disposal": "Follow local waste sorting guidelines once an item is detected.",
        }

    key = str(waste_class).strip().lower().replace("-", "_").replace(" ", "_")

    if key in RECYCLING_SUGGESTIONS:
        return RECYCLING_SUGGESTIONS[key]

    return {
        "reuse_idea": f"No specific reuse tip listed for '{waste_class}'. Consider repurposing if safe and clean.",
        "eco_disposal": f"Check local sorting rules for '{waste_class}' before disposing.",
    }
    """
    Generates intelligent recycling and reuse suggestions
    based on the waste class, now returning 1 universal idea each.
    """
    class_key = waste_class.title()  # Ensure correct casing

    if class_key in RECYCLING_SUGGESTIONS:
        suggestions = RECYCLING_SUGGESTIONS[class_key]
        return {
            'reuse_idea': suggestions['reuse'][0],
            'eco_disposal': suggestions['dispose'][0]
        }
    else:
        return {
            'reuse_idea': "No specific reuse idea found. Consider searching sustainable practices.",
            'eco_disposal': "Check local guidelines for proper disposal of this waste type."
        }