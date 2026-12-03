"""Export measured images without discarding support, dimensions or physical quantity."""
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
import csv

import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

from .archive import array_content, encode_json
from .units import Invalid, real


POSITIVE=np.asarray([[19,23,50],[39,49,106],[46,91,154],[42,150,172],[126,205,177],[248,238,166]])
SIGNED=np.asarray([[59,56,143],[88,115,182],[151,181,222],[224,229,240],[241,182,143],[221,122,81],[137,45,72]])


def map_entries(measurement):
    found={}
    for name,panel in measurement.items():
        if isinstance(panel,dict) and {'image','support','x_mm','y_mm'}<=set(panel):
            found[name]=panel
    for parent in ('images','actual_point_responses'):
        found.update({name:r for name,r in measurement.get(parent,{}).items()
                      if isinstance(r,dict) and {'image','support','x_mm','y_mm'}<=set(r)})
    ledger=measurement.get('actual_physical_seat_ledger')
    if isinstance(ledger,dict) and isinstance(ledger.get('seat_ledger_image'),dict):
        found['seat_ledger_image']=ledger['seat_ledger_image']
    return found


@dataclass(frozen=True)
class SpatialMap:
    identity: str
    pixels: np.ndarray
    support: np.ndarray
    x: np.ndarray
    y: np.ndarray
    unit: str
    signed: bool

    @classmethod
    def from_result(cls,sample,key=None):
        result=map_entries(sample)
        prefer='total_mass_image' if 'total_mass_image' in result else next(iter(result),None)
        label=key or prefer
        if label not in result:
            raise Invalid('The saved scientific report has no measured raster with the requested physical coordinates.')
        field=result[label]
        image=np.asarray(field['image'],float)
        accept=np.asarray(field['support'],bool)
        x=np.asarray(field['x_mm'],float)
        y=np.asarray(field['y_mm'],float)
        if image.ndim!=2 or image.shape!=accept.shape or x.ndim!=1 or y.ndim!=1 or image.shape!=(len(y),len(x)):
            raise Invalid('The measured image and its native physical axes are not aligned.')
        if not accept.any() or min(len(x),len(y))<2 or not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(image[accept]).all():
            raise Invalid('Physical spatial export requires supported finite pixels and both physical axes.')
        if x[0]>x[-1]:
            x,image,accept=x[::-1],image[:,::-1],accept[:,::-1]
        if y[0]>y[-1]:
            y,image,accept=y[::-1],image[::-1],accept[::-1]
        if (np.diff(x)<=0).any() or (np.diff(y)<=0).any():
            raise Invalid('The measured survey requires monotone axis coordinates.')
        return cls(label,image,accept,x,y,str(field.get('unit','reported physical values')),np.min(image[accept])<0)

    @property
    def label(self):
        replaces={'total_mass_image':'Recovered magnetic material','image':'Physical spatial image','difference':'Independent return difference',
                  'physically_sharing':'Common observation scope','actual_focus_response_image':'Measured point response'}
        return replaces.get(self.identity,self.identity.replace('-',' ').replace('_',' ').capitalize())

    def extent(self):
        dx=(self.x[-1]-self.x[0])/(2*(len(self.x)-1))
        dy=(self.y[-1]-self.y[0])/(2*(len(self.y)-1))
        return (float(self.x[0]-dx),float(self.x[-1]+dx),float(self.y[0]-dy),float(self.y[-1]+dy))

    def range(self,span=None):
        if span is not None:
            if not isinstance(span,list) or len(span)!=2:
                raise Invalid('Supply two explicit limits in the map unit.')
            low,high=[real(x,'Physical map display limit',-1e12,1e12) for x in span]
            if low>=high:
                raise Invalid('The map display limits need positive physical span.')
            return low,high
        low,high=np.percentile(self.pixels[self.support],[1,99.6])
        if self.signed:
            max_=max(abs(high),abs(low),1e-12)
            low,high=-max_,max_
        elif high-low<=max(abs(low)*1e-8,1e-12):
            high=low+max(abs(low)*1e-5,1e-12)
        return float(low),float(high)

    def metadata(self,bounds):
        retain=self.pixels[self.support]
        return {'layer':self.identity,'unit':self.unit,'physical_raster_shape':list(self.pixels.shape),
                'raw_row_y_order':'ascending','annotated_png_row_y_order':'descending',
                'valid_values':int(self.support.sum()),'actual_supported_minmax':[float(retain.min()),float(retain.max())],
                'display_range':list(bounds),'pixel_center_x_mm':self.x.tolist(),'pixel_center_y_mm':self.y.tolist(),
                'native_support_applies':'Unsupported locations have no scientific interpretation.',
                'scope_mm':list(self.extent()),'colormap':'signed divergence' if self.signed else 'positive sequential'}

    def colormap(self,value):
        palette=SIGNED if self.signed else POSITIVE
        colors=np.stack([np.interp(value,np.linspace(0,1,len(palette)),palette[:,i]) for i in range(3)],axis=-1)
        return np.rint(colors).astype(np.uint8)

    def rgba(self,bounds):
        low,high=bounds
        normalized=np.where(self.support,np.clip((self.pixels-low)/(high-low),0,1),0)
        rgb=self.colormap(normalized)
        transparent=self.support.astype(np.uint8)*255
        return np.concatenate((rgb,transparent[...,None]),axis=-1)[::-1]


def _font(size,bold=False):
    resource=Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    if resource.is_file():
        return ImageFont.truetype(str(resource),size)
    return ImageFont.load_default(size=size)


def _number(text):
    if abs(text)<1e-14:
        return '0'
    if abs(text)<.002 or abs(text)>1e4:
        return f'{text:.3g}'
    return f'{text:.4f}'.rstrip('0').rstrip('.')


def png(view,bounds=None):
    span=view.range(bounds)
    sheet=Image.new('RGB',(956,742),(240,243,252))
    draw=ImageDraw.Draw(sheet)
    head=_font(27,True)
    body=_font(16)
    axis=_font(13)
    draw.text((53,35),view.label,fill=(20,25,54),font=head)
    draw.text((55,72),view.unit,fill=(61,72,115),font=body)
    xmin,xmax,ymin,ymax=view.extent()
    magnify=min(640/max(xmax-xmin,1e-9),511/max(ymax-ymin,1e-9))
    w=max(1,int(round((xmax-xmin)*magnify)))
    h=max(1,int(round((ymax-ymin)*magnify)))
    x0=100+(642-w)//2
    y0=127+(511-h)//2
    draw.rectangle((x0,y0,x0+w,y0+h),fill=(211,221,238),outline=(109,121,154))
    picture=Image.fromarray(view.rgba(span),'RGBA').resize((w,h),Image.Resampling.NEAREST)
    sheet.paste(picture,(x0,y0),picture)
    draw.rectangle((x0,y0,x0+w,y0+h),outline=(109,121,154),width=1)
    for i in range(5):
        f=i/4
        xx=x0+w*f
        yy=y0+h-h*f
        draw.line((xx,y0+h,xx,y0+h+7),fill=(46,56,104))
        draw.line((x0-7,yy,x0,yy),fill=(46,56,104))
        draw.text((xx,y0+h+16),_number(xmin+(xmax-xmin)*f),fill=(38,52,94),font=axis,anchor='mm')
        draw.text((x0-10,yy),_number(ymin+(ymax-ymin)*f),fill=(38,52,94),font=axis,anchor='rm')
    draw.text((x0+w/2,y0+h+41),'Survey x (mm)',font=body,fill=(28,43,80),anchor='mm')
    draw.text((23,y0+h/2),'y (mm)',font=axis,fill=(28,43,80),anchor='lm')
    ramp=np.repeat(view.colormap(np.linspace(1.,0.,h))[:,None,:],21,axis=1)
    sheet.paste(Image.fromarray(ramp),(x0+w+47,y0))
    for i in range(5):
        f=i/4
        color=span[1]-(span[1]-span[0])*f
        draw.text((x0+w+77,y0+h*f),_number(color),fill=(38,52,94),font=axis,anchor='lm')
    evidence=PngImagePlugin.PngInfo()
    evidence.add_text('momentraster_measurement',encode_json(view.metadata(span)).decode())
    data=BytesIO()
    sheet.save(data,format='PNG',pnginfo=evidence)
    return data.getvalue()


def csv_bytes(view):
    output=StringIO()
    rows=csv.writer(output,lineterminator='\n')
    rows.writerow(['survey_x_mm','survey_y_mm','value','unit','usable_native_support'])
    for i,y in enumerate(view.y):
        for j,x in enumerate(view.x):
            keep=bool(view.support[i,j])
            rows.writerow([float(x),float(y),float(view.pixels[i,j]) if keep else '',view.unit,int(keep)])
    return output.getvalue().encode()


def products(view):
    return {'map/physical.png':png(view),'map/values.csv':csv_bytes(view),
            'map/spatial.json':encode_json(view.metadata(view.range())),
            'map/values.npy':array_content(view.pixels),'map/support.npy':array_content(view.support),
            'map/x_mm.npy':array_content(view.x),'map/y_mm.npy':array_content(view.y)}
