from typing import Optional, Dict, List, Tuple

class EatingDrinking:
    """一件事：吃/喝规则（人框上部40% + 道具中心点落入）"""
    def __init__(self, prop_conf=0.45):
        self.prop_conf = prop_conf
        self.drink_names = {'bottle','cup','wine glass','bowl'}
        self.food_names  = {'apple','banana','sandwich','orange','pizza','donut','cake','hot dog'}
        self.prop_names  = list(self.drink_names | self.food_names)

    @staticmethod
    def _near_mouth(person_xyxy: Tuple[int,int,int,int], prop_xyxy: Tuple[int,int,int,int]) -> bool:
        x1,y1,x2,y2 = person_xyxy
        px = (prop_xyxy[0]+prop_xyxy[2]) / 2.0
        py = (prop_xyxy[1]+prop_xyxy[3]) / 2.0
        top40 = y1 + 0.4*(y2-y1)
        return (x1<=px<=x2) and (y1<=py<=top40)

    def infer(self, person: Dict, props: List[Dict]) -> Optional[str]:
        for p in props:
            if p['conf'] < self.prop_conf: 
                continue
            if self._near_mouth(person['xyxy'], p['xyxy']):
                if p['name'] in self.drink_names:
                    return 'drinking'
                if p['name'] in self.food_names:
                    return 'eating'
        return None
