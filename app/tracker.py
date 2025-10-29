from typing import Dict, Tuple, List, Tuple as Tup
import time

class SimpleLineCounter:
    """Centroid-based tracker + vertical line cross counter."""
    def __init__(self, line_x: int):
        self.line_x = line_x
        self.person_tracks: Dict[int, Tuple[int, float]] = {}
        self.next_id = 0
        self.count_in = 0   # left -> right
        self.count_out = 0  # right -> left

    def update(self, detections: List[Tup[int,int,Tup[int,int,int,int]]]):
        """
        detections: [(cx, cy, (x1,y1,x2,y2)), ...]
        Returns list of (id, (x1,y1,x2,y2))
        """
        new_tracks = {}
        annotations = []

        for (cx, cy, box) in detections:
            matched_id = None
            min_dist = 60  # pixels
            for pid, (prev_x, _) in self.person_tracks.items():
                dist = abs(cx - prev_x)
                if dist < min_dist:
                    matched_id = pid
                    min_dist = dist

            if matched_id is None:
                matched_id = self.next_id
                self.next_id += 1

            prev_x = self.person_tracks.get(matched_id, (cx, time.time()))[0]
            if prev_x < self.line_x <= cx:
                self.count_in += 1
            elif prev_x > self.line_x >= cx:
                self.count_out += 1

            new_tracks[matched_id] = (cx, time.time())
            annotations.append((matched_id, box))

        self.person_tracks = new_tracks
        return annotations
