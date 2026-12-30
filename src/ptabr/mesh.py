"""Outlines of cells and faces, built from the mesh arrays."""
import numpy as np


class Shapes:
    def __init__(self, area):
        d = area.data
        self.xy, self.ends = d["FacePoints Coordinate"], d["Faces FacePoint Indexes"]
        self.cells = d["Cells FacePoint Indexes"]
        self.bends = {}         # faces that bend between their two face points
        info, pts = d["Faces Perimeter Info"], d["Faces Perimeter Values"]
        if info is not None and pts is not None:
            for i in np.flatnonzero(info[:, 1] > 0):
                s, c = info[i]
                self.bends[tuple(self.ends[i].tolist())] = pts[s:s + c]

    def _path(self, p, q):
        """Points from face point p up to, not including, q."""
        if (p, q) in self.bends:
            return [self.xy[p], *self.bends[p, q]]
        if (q, p) in self.bends:
            return [self.xy[p], *self.bends[q, p][::-1]]
        return [self.xy[p]]

    def ring(self, i):
        """Cell i as an open ring of points."""
        ids = [k for k in self.cells[i].tolist() if k >= 0]
        return np.array([c for p, q in zip(ids, ids[1:] + ids[:1]) for c in self._path(p, q)])

    def line(self, i):
        """Face i from its first face point to its second."""
        p, q = self.ends[i].tolist()
        return np.array([*self._path(p, q), self.xy[q]])
