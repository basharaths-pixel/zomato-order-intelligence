from src.data.cleaning import audit
if __name__=="__main__":
    a,b=audit()
    print("Audit complete:",len(a),len(b))
