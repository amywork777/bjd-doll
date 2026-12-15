from build import *
def ellipse(p,r):return M.sphere(1,96).scale(r).translate(p)
def face(h):
    base=mesh(h)
    x,y,z=base.vertices.T
    # Fair the faceted ends of the brow ridges before cutting lid creases.
    weight=np.clip((-y-1)/3,0,1)*np.exp(-((abs(x+2)-12)/5.8)**4-((z-273)/3.1)**4)
    op=tm.smoothing.laplacian_calculation(base)
    for _ in range(14):
        base.vertices+=.48*weight[:,None]*(op@base.vertices-base.vertices)
    m=mesh(solid(base).refine(6))
    x,y,z=m.vertices.T
    u=abs(x+2)
    def g(t,w):return np.exp(-(t/w)**2)
    # Raised outer canthi, curved upper lash ledge and lower lid roll
    q=(u-7.8)/4.95
    rim=269.6+1.08*q
    arc=np.maximum(0,1-q*q)
    mask=np.clip((1.07-abs(q))*7,0,1)
    high=rim+1.65*arc
    low=rim-1.12*arc
    relief=mask*(.83*g(z-high,.44)+.35*g(z-low,.43)-.32*g(z-high+.52,.29)
                 -.18*g(z-low-.44,.23)+.32*g(z-rim,1.12)*arc)
    relief+=.42*g(z-high-1.52,.68)*g(q,.94)
    relief+=.48*g(u-12.8,1.12)*g(z-270.7-.4*(u-12.8),.32)
    # Nose bridge, alae, nostril dimples, philtrum
    relief+=.53*g(u,.96)*g(z-266.1,2.4)+.38*g(u-1.14,.52)*g(z-264.65,.46)
    relief-=.51*g(u-.91,.37)*g(z-264.38,.23)+.15*g(u,.34)*g(z-263.25,.6)
    line=261.75+.46*(u/3.35)**2+.085*g(u,.52)
    msk=np.exp(-(u/3.12)**4)
    relief+=msk*(.72*g(z-line-.38-.22*g(u-.85,.56),.36)+.8*g(z-line+.5,.43)
                  -.37*g(z-line,.18)-.19*g(z-line+1.16,.36))
    relief-=.25*g(u-3.04,.33)*g(z-262.15,.29)
    y-=relief*np.clip((-y-2.4)/1.9,0,1)
    return solid(m).simplify(.009)
def head():
    c=A([-2,9,250])
    h=face(source('head'))
    h=clip(h+ball(c,6.58)+loft([[250,-2,9,6.55,6.55],[252,-2,8.86,6.19,6.19],[255,-2,8.57,4.94,4.94],[258,-2,8.12,4.12,4.12],[260,-2,8,4,4]]),c+[0,0,.15],[0,0,1])-ball(c,4.61)
    h=h+rod([-2,9,287],[-2,9,299.71],2.05)+ball([-2,9.7,281.5],18.5,128).trim_by_plane([0,0,1],299.56)
    h=h-bore([c,[-2,9,277]])
    p=A([-2,7,285])
    cap=clip(h,p+[0,0,.17],[0,0,1])
    h=clip(h,p,[0,0,-1])
    cavity=clip(ellipse([-2,7,281],[13.52,13.36,14.4]),p-[0,0,3.25],[0,0,-1])
    h=h-cavity-rod(p-[0,0,5],p+[0,0,1],11.48,112)
    cap=cap+rod(p-[0,0,2.42],p+[0,0,1],11.16,112)
    cap=cap-rod(p-[0,0,4],p+[0,0,2],9.28,112)-ellipse(p+[0,0,1.2],[9.28,9.28,10.75])
    for sign in (-1,1):
        a=p+[sign*14.25,0,0]
        h=h-rod(a-[0,0,1.29],a+[0,0,1],1.13)
        cap=cap-rod(a,a+[0,0,1.46],1.13)
        h=h-rod([-2+sign*4,7,274],[-2+sign*4,27,269],1.72)
    save('headcap',cap)
    save('head',h)
def torso():
    w=A([-2,5.5,204]);n=A([-2,9,250]);junction=A([-2,6,231])
    chest=source('chest')+clip(ball(w,8.88),w,[0,0,1])
    pelvis=source('pelvis')
    for sign in (-1,1):
        a=A([-2+sign*21,11.5,231])
        hip=A([-2+sign*15,6,160])
        chest=chest+clip(ball(a,7.78),a,[-sign,0,-.12])
        chest=chest-ball(a,5.81)-bore([a,junction])
        pelvis=pelvis+clip(ball(hip,9.92),hip,[0,0,1])
        pelvis=pelvis-ball(hip,7.81)-bore([hip,[-2,6.7,170]])
    chest=clip(chest,w+[0,0,.15],[0,0,1])-ball(w,6.81)-bore([w,junction,n,n+[0,0,6]])
    pelvis=clip(pelvis,[0,0,160.15],[0,0,1])-bore([[-2,6.7,170],[-2,7,180],w,junction])
    save('chest',chest)
    save('pelvis',pelvis)
    for sign,side in [(-1,'left'),(1,'right')]:
        a=A([-2+sign*20,5.4,30])
        foot=source(side+'_foot')-bore([[-2+19*sign,4,45],a,[-2+20*sign,4,17]])
        save(side+'_foot',foot)
if __name__=='__main__':
    torso()
    head()
