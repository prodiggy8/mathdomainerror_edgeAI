from pydantic import BaseModel, Json
from typing import List, Literal

class ImageMetadata(BaseModel):
    # image/metadata template
    id: str
    filename: str
    filepath: str
    filetype: str
    filesize: int
    width: int
    height: int
    format: str
    mode: str
    created_at: str  # ISO 8601 format
    updated_at: str  # ISO 8601 format
    additional_info: Json = None  # Optional field for any extra metadata

    
class RuleModel(BaseModel):
    # image/metadata template
    id: str
    rhs: List[str]
    active: bool = True
    created_by: str = 'System'
    confidence: float = 0
    support: float = 0

    @property
    def get_lhs(self):
        return [i.value for i in self.lhs]

class PredictionModel(BaseModel):
    Pest: str = None
    # output template

class Operators:
    def equal(a, b):
        return a == b
    
    def notequal(a, b):
        return a != b
    
    def contains(a, b):
        return a in b
    
    def notcontains(a, b):
        return a not in b
    
    def wildcard(a, b):
        m, n = len(a), len(b)
        
        dp = [[False] * (n + 1) for _ in range(m + 1)]

        dp[0][0] = True

        for i in range(1, m + 1):
            if a[i - 1] == '*':
                dp[i][0] = dp[i - 1][0]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if a[i - 1] == b[j - 1] or a[i - 1] == '?':
                    dp[i][j] = dp[i - 1][j - 1]
                elif a[i - 1] == '*':
                    dp[i][j] = dp[i - 1][j] or dp[i][j - 1]
        
        return dp[m][n]
    
enum_functions = {
    'equal': Operators.equal,
    'notequal': Operators.notequal,
    'contains': Operators.contains,
    'notcontains': Operators.notcontains,
    'wildcard': Operators.wildcard
}

def sanitize_request():
    return None