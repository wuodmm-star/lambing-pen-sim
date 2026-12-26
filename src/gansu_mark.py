"""gansu_mark.py <list> <columns> "row:cols yes ..." "row:cols unsure ..." : everything else on the sheet is marked "no lamb" """
import sys
I=[int(x) for x in open(sys.argv[1]).read().split()]; c=int(sys.argv[2]); P=lambda s:{int(r.split(":")[0])*c+int(k) for r in s.split() for k in r.split(":")[1].split(",") if k!=""}
y,u=P(sys.argv[3]),P(sys.argv[4]) if len(sys.argv)>4 else set(); D="data/real/gansu/"
open(D+"lamb_yes.txt","a").write(" ".join(str(I[k]) for k in sorted(y))+"\n"); open(D+"lamb_no.txt","a").write(" ".join(str(I[k]) for k in range(len(I)) if k not in y and k not in u)+"\n"); open(D+"lamb_unsure.txt","a").write(" ".join(str(I[k]) for k in sorted(u))+"\n"); print(len(y),"yes",len(u),"unsure")
