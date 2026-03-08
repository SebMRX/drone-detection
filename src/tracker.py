"""
Centroid Tracker - Kareler arasi drone ID tutma
Kaynak: Klasik centroid tracking algoritmasi (Euclidean distance bazli)
"""

from collections import OrderedDict
import numpy as np
from scipy.spatial import distance as dist


class CentroidTracker:
    def __init__(self, max_disappeared=30):
        """
        max_disappeared: Bir drone kac kare goruntulenemezse kayit silinir
        """
        self.next_id = 0
        self.objects = OrderedDict()       # {id: centroid}
        self.disappeared = OrderedDict()   # {id: kac_karedir_yok}
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, object_id):
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, bounding_boxes):
        """
        bounding_boxes: [(x1,y1,x2,y2), ...] listesi
        Return: {id: centroid} dict
        """
        # Hic tespit yoksa tum nesneleri kayip say
        if len(bounding_boxes) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return self.objects

        # Yeni merkezleri hesapla
        input_centroids = np.zeros((len(bounding_boxes), 2), dtype="int")
        for i, (x1, y1, x2, y2) in enumerate(bounding_boxes):
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            input_centroids[i] = (cx, cy)

        # Ilk kayit - hepsini ekle
        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
            return self.objects

        # Mevcut nesnelerle yeni tespitleri eslestir (minimum mesafe)
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        D = dist.cdist(np.array(object_centroids), input_centroids)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            obj_id = object_ids[row]
            self.objects[obj_id] = input_centroids[col]
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        # Eslesmemis satirlar (kaybolan nesneler)
        unused_rows = set(range(D.shape[0])) - used_rows
        for row in unused_rows:
            obj_id = object_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self.deregister(obj_id)

        # Eslesmemis sutunlar (yeni nesneler)
        unused_cols = set(range(D.shape[1])) - used_cols
        for col in unused_cols:
            self.register(input_centroids[col])

        return self.objects
