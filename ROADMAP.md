1. Prototype :

- [x] Utilisation d'un dataset d'images comme MNIST/CIFAR-10/TinyImageNet (en fonction de la puissance/VRAM du GPU)
- [x] Implémentation du noising process fonctionnelle
- [x] Implémentation d'un réseau type U-net simple appliqué à la diffusion
- [x] Débruitage des images de tests par inférence du modèle
- [ ] [OPT] Implémentation de la métrique FID pour comparé les distributions des images

2. Pipeline
- [ ] Vérifier la normalisation des données ([-1; 1])
- [ ] Amélioration de la pipeline :
  - [ ] Injecter le temporal embedding dans **l'encodeur** et **le décodeur**
  - [ ] [OPT] Ajout de Dropout et Batch Normalization ?
  - [ ] [OPT] Ajout de profondeur dans le modèle ?
  - [ ] [OPT] Implémentation de la métrique FID pour comparé les distributions des images
- [ ] Créer une CLI simple pour :
  - [ ] Train les modèles les sauvegarder, ainsi que faire des checkpoints
  - [ ] Générer des samples à partir de bruit, ou à partir d'une image
