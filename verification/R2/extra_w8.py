from confirm import *
for n,r,a in load("blind"):
    if n=="W8_k0.5_blind_refit":
        d,_=test(n,r,a,524288,[7331,5])
        save('extra_w8.csv',[d])
        print(d)
