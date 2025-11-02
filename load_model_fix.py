"""
Fix pour charger le modèle resnet32 avec la nouvelle API Keras
"""
import tensorflow as tf
import tf_keras
from pathlib import Path
import os

def fetch_tf_model_fixed(dataset='cifar10', model='resnet32'):
    """
    Version corrigée de fetch_tf_model compatible avec Keras 3.x
    Utilise tf_keras pour charger les anciens modèles TF 2.x
    """
    url = 'https://storage.googleapis.com/seldon-models/alibi-detect/classifier/'
    path_model = f'{url}{dataset}/{model}/model.h5'
    
    fname = f'{model}.h5'
    
    save_path = tf.keras.utils.get_file(fname, path_model)
    
    model = tf_keras.models.load_model(save_path)
    
    return model

