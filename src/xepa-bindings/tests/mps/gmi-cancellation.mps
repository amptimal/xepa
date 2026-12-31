NAME          cancel
ROWS
 N  cost
 L  a
 L  b
 G  c
COLUMNS
    x  cost  1.25  a  1
    x  b  -1  c  0.25
    u  a  1  b  -1
    v  cost  -3  b  1
    v  c  -1
    z  cost  1  c  1
RHS
    rhs  a  3  b  -1
    rhs  c  -1.25
BOUNDS
 LO bound  x  1
 UP bound  x  3
 LO bound  u  -1
 UP bound  u  4
 UP bound  v  4
 BV bound  z
ENDATA
