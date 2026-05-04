
def snake(n):
    
    left, right = 0, n-1
    top, bottom = 0, n-1
    matrix = [[ 0 for _ in range(n) ] for _ in range(n)]
    start = 1
    while left <= right and top <= bottom:
        
        # left -> right
        for j in range(left, right+1):
            matrix[top][j] = start
            start += 1
        top += 1
        
    
        # top -> bottom
        for i in range(top, bottom+1):
            matrix[i][right] = start
            start += 1
        right -= 1
        
        # right -> left
        for j in range(right, left-1, -1):
            matrix[bottom][j] = start
            start += 1
        bottom -= 1
        
        # bottom -> top
        for i in range(bottom, top-1, -1):
            matrix[i][left] = start
            start += 1
        left += 1
        
    return matrix

N = 5
matrix = snake(N)
for row in matrix:
    print(row)
    
