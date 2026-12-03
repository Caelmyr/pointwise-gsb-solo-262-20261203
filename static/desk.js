"use strict";

const byId = id => document.getElementById(id);
const active = {catalog:[],names:[],store:[],cache:new Map(),source:null,mode:"mass",view:null,layer:null,busy:false};
const modeGlyphs = {raw:"▤",track:"⟶",harmonics:"≋",blank:"⊖",reference:"◈",xspace:"▦",relaxation:"≈",mass:"⊡",
  "multi-band":"≣",return:"⇄",directions:"↔",resolution:"⊙",coverage:"▧",camera:"◇","coil-comparison":"⟐",
  "local-condition":"◎","raw-recovery":"∿","frequency-reference":"⋮",survey:"⊕"};
const layerNames = {total_mass_image:"All material",overall_sensitivity:"Source reach",image:"Physical image",
  native_raster:"Native pickup raster",track_velocity_image:"Field-zero speed",blank_corrected_raster:"Blank-corrected induction",
  "slow-stock":"Slow reference material","fast-stock":"Fast reference material",difference:"Observed return difference",
  prior_common:"First visit",current_common:"Independent return",physically_sharing:"Common observation",
  difference_image:"Direction difference",increasing_image:"Increasing x",decreasing_image:"Decreasing x",
  actual_focus_response_image:"Point response",relative_sensitivity_image:"Relative sensitivity",
  actual_camera_frame:"Survey camera original",seat_ledger_image:"Apparent seat ledger map"};
const positive = [[21,29,67],[38,50,110],[49,92,158],[60,155,185],[140,211,195],[249,232,161]];
const signed = [[62,48,141],[90,118,191],[167,196,230],[232,234,248],[243,177,144],[219,120,82],[137,45,70]];

function text(tag,value,klass) {
  const node=document.createElement(tag);
  if (value!==undefined&&value!==null) node.textContent=value;
  if (klass) node.className=klass;
  return node;
}
function control(caption,action,klass="flat") {
  const button=text("button",caption,klass);button.type="button";button.addEventListener("click",action);
  return button;
}
function displayNumber(number,precision=4) {
  if (number===undefined||number===null) return "Unavailable";
  if (Array.isArray(number)) return number.map(one=>displayNumber(one,precision)).join(" / ");
  if (typeof number!=="number") return String(number);
  if (Math.abs(number)<1e-12) return "0";
  return Math.abs(number)<.001 || Math.abs(number)>100000 ?
    number.toExponential(3) : Intl.NumberFormat("en",{maximumFractionDigits:precision}).format(number);
}
let feedbackTimer;
function notify(message) {
  byId("message").textContent=message;
  clearTimeout(feedbackTimer);
  if (message) feedbackTimer=setTimeout(()=>{byId("message").textContent="";},7000);
}
async function api(url,convention={}) {
  const response=await fetch(url,convention);
  if (!response.ok) {
    const failure=await response.json().catch(()=>({}));
    throw Error(failure.error||`Local measurement returned HTTP ${response.status}.`);
  }
  return response.json();
}
function post(url,value={}) {return api(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(value)});}
function selected(){return active.catalog.find(v=>v.id===active.mode);}
function optionLabel(key){return layerNames[key]||key.replaceAll("_"," ").replaceAll("-"," ");}
function download(label,url,klass="flat") {const a=text("a",label,klass);a.href=url;a.download="";return a;}
async function sourceList() {active.store=(await api("/api/originals")).sources;}
async function fieldSeatList() {fieldSeatStore=(await api("/api/field-seats")).field_seats;}
function showStudy() {
  const src=active.source;
  byId("study-title").textContent=src?.title||"Open a native induction acquisition";
  byId("study-kind").textContent=src?.origin_kind==="Synthetic inert magnetic material"?"Synthetic teaching capture":src?.origin_kind||"Local instrument";
  byId("study-identity").textContent=src?`${src.native_visit} · ${src.drives.length} drives · ${src.receivers.length} coils`:"";
  const anchor=byId("get-original");
  anchor.hidden=!src;
  if(src){anchor.href="/api/originals/"+src.archive_id+"/original.zip";anchor.download="";}
}
async function example(key) {
  const response=await post("/api/examples/"+key);
  const src=response.source;active.cache.set(src.archive_id,src);await sourceList();return src;
}
async function stored(id) {
  if(!active.cache.has(id)) active.cache.set(id,await api("/api/originals/"+id));
  return active.cache.get(id);
}
function field(label,id,type,value,properties={}) {
  const holder=text("label",label), input=text("input");input.id="set-"+id;input.type=type;input.value=value??"";
  for(const [name,val] of Object.entries(properties)) input.setAttribute(name,val);
  holder.append(input);return holder;
}
function select(label,id,options,value) {
  const holder=text("label",label),choices=text("select");choices.id="set-"+id;
  for(const [name,description] of options){const option=text("option",description);option.value=name;choices.append(option);}
  if(value!==undefined&&value!==null) choices.value=value;
  if(choices.selectedIndex<0) choices.selectedIndex=0;
  holder.append(choices);return holder;
}
function grouped(...children){const parent=text("div",null,"dual");parent.append(...children);return parent;}
const jsonChoices={
  fit:["Reconstruction controls",{}],
  gridding:["Physical gridding controls",{}],
  metrology:["Physical area and section",null],
  fitted_bands:["Fit frequency IDs",null],
  return_scope:["Acceptance tolerance",{}],
  sites:["Known survey sites",null],
  polygon_mm:["Mass aperture coordinates",null],
  harmonic_windows:["Compared harmonic orders",null],
  placements:["Known material placements",null],
};
let fieldSeatStore=[];
function jsonField(id,value) {
  const [label,initial]=jsonChoices[id];
  const wrap=text("details",null,"details"), t=text("textarea");t.id="set-"+id;t.rows=4;
  t.value=value===undefined ? initial===null ? "" : JSON.stringify(initial,null,2) : JSON.stringify(value,null,2);
  const header=text("summary",label), forText=text("label","JSON");forText.append(t);
  wrap.append(header,forText);return wrap;
}
function fieldSeatChoices(side,kind){
  const src=active.source;
  return fieldSeatStore.filter(x=>x.side===side&&x.kind===kind)
    .map(x=>[x.identity,`${x.source_name} · ${x.paired_scan_id.slice(-6)}`]);
}
function seatSelect(label,id,side,kind,old){
  const holder=text("label",label),choices=text("select");choices.id="set-"+id;
  choices.append(new Option("Not retained (pending)",""));
  for(const [value,name] of fieldSeatChoices(side,kind)){const opt=text("option",name);opt.value=value;choices.append(opt);}
  if(old)choices.value=old;
  holder.append(choices);return holder;
}
function seatLedgerControls(old={}){
  const wrap=text("details",null,"details");wrap.id="field-seat-controls";
  const o=old.field_seat||{};
  const header=text("summary","Actual physical seat ledger (independent Hall)");
  const body=text("div",null,"seat-ledger");
  const lock=select("Locked calibration track (one per shift)","fs-locked",
    [["west","West track → west seat only"],["east","East track → east seat only"]],o.locked_track||"west");
  body.append(lock);
  const compare=text("label","Compare opposite track without signing");
  const cb=text("input");cb.type="checkbox";cb.id="set-fs-compare";cb.checked=!!o.compare_other_track;
  compare.prepend(cb);body.append(compare);
  const band=field("Drive frequency (Hz)","fs-band","number",o.band_hz??1700,{min:5,max:120000,step:1});
  body.append(band);
  body.append(text("h4","Calibration tracks (same native scan)"));
  body.append(grouped(
    seatSelect("West track","fs-west-track","west","off-axis-calibration-track",o.west_track),
    seatSelect("East track","fs-east-track","east","off-axis-calibration-track",o.east_track)));
  body.append(text("h4","Service excitation readbacks"));
  body.append(grouped(
    seatSelect("West service piece","fs-west-service","west","service-excitation-readback",o.service_pieces?.west),
    seatSelect("East service piece","fs-east-service","east","service-excitation-readback",o.service_pieces?.east)));
  const rr=o.return_recheck||{};
  const re=text("label","Independent return recheck (second bag, same plate)");
  const rcb=text("input");rcb.type="checkbox";rcb.id="set-fs-return";rcb.checked=!!old.field_seat?.return_recheck;
  re.prepend(rcb);body.append(re);
  const rbox=text("div",null,"seat-return");rbox.id="fs-return-box";rbox.hidden=!rcb.checked;
  rcb.addEventListener("change",()=>{rbox.hidden=!rcb.checked;});
  const src=active.source;
  const otherStores=active.store.filter(x=>x.identity!==src.archive_id)
    .map(x=>[x.identity,`${x.title} · ${x.visit}`]);
  rbox.append(select("Return capture","fs-return-secondary",[["","Choose return capture"],...otherStores],rr.secondary));
  rbox.append(grouped(
    seatSelect("Return west track","fs-r-west-track","west","off-axis-calibration-track",rr.west_track),
    seatSelect("Return east track","fs-r-east-track","east","off-axis-calibration-track",rr.east_track)));
  rbox.append(grouped(
    seatSelect("Return west service","fs-r-west-service","west","service-excitation-readback",rr.service_pieces?.west),
    seatSelect("Return east service","fs-r-east-service","east","service-excitation-readback",rr.service_pieces?.east)));
  rbox.append(field("Apparent mass difference limit (mg)","fs-mass-limit","number",rr.mass_difference_limit_mg??0.07,
    {min:0.002,max:100,step:"any"}));
  body.append(rbox);
  wrap.append(header,body);
  return wrap;
}
function readSeatLedger(){
  const enabled=byId("field-seat-controls");
  if(!enabled)return undefined;
  const val=id=>byId(id)?.value||"";
  const ledger={
    locked_track:byId("set-fs-locked").value,
    compare_other_track:byId("set-fs-compare").checked,
    band_hz:Number(byId("set-fs-band").value),
    west_track:val("set-fs-west-track"),east_track:val("set-fs-east-track"),
    service_pieces:{west:val("set-fs-west-service"),east:val("set-fs-east-service")},
  };
  if(byId("set-fs-return").checked){
    ledger.return_recheck={
      secondary:val("set-fs-return-secondary"),
      west_track:val("set-fs-r-west-track"),east_track:val("set-fs-r-east-track"),
      service_pieces:{west:val("set-fs-r-west-service"),east:val("set-fs-r-east-service")},
      mass_difference_limit_mg:Number(byId("set-fs-mass-limit").value),
    };
  }
  return ledger;
}
function drawControls(old={},sibling=null) {
  const current=selected(),src=active.source;
  if(!current)return;
  byId("operation-title").textContent=current.label;
  byId("operation-help").textContent=current.purpose;
  const form=[];
  if(current.independent_return){
    const matches=active.store.filter(x=>x.identity!==src.archive_id).map(x=>[x.identity,x.title]);
    form.push(select("Independent acquisition","secondary",[["","Choose original"],...matches],sibling));
    form.push(control("Open teaching return",async()=>{
      try{
        const was=getInput();
        const next=await example("independent-return");
        drawControls(was,next.archive_id);notify("Independent return acquisition opened.");
      }catch(error){notify(error.message);}
    }));
  }
  if(current.controls.includes("band"))form.push(select("Physical drive frequency","band",src.drives.map(x=>[x.id,`${x.frequency_hz} Hz${x.spectral_held?" · holdout":""}`]),old.band));
  if(current.controls.includes("sweep"))form.push(select("Recorded sweep","sweep",src.sweeps.map((x,i)=>[x.id,`Sweep ${i+1} · ${x.direction}${x.role==="held"?" · held":""}`]),old.sweep));
  if(current.controls.includes("coil"))form.push(select("Receiver channel","coil",src.receivers.map(x=>[x.id,x.id.replaceAll("-"," ")]),old.coil));
  if(current.controls.includes("row"))form.push(field("Native survey row","row","number",old.row??Math.floor(src.acquisition_shape[2]/2),{min:0,max:src.acquisition_shape[2]-1,step:1}));
  if(current.controls.includes("material"))form.push(select("Measured material reference","material",src.material_references.map(x=>[x.id,x.label]),old.material));
  for(const [name,label,initial,min,max,step] of [
    ["through","Maximum observed harmonic",current.id==="relaxation"||current.id==="raw-recovery"?13:9,1,23,1],
    ["inverse_cap","Maximum inverse gain",4.5,1,40,.1],["frame","Camera frame index",0,0,31,1],
    ["point_radius","Measured aperture (mm)",1.4,.05,26,.05],["phase_limit_deg","Phase tolerance (°)",2.9,.05,45,.05],
    ["minimum","Minimum native support",4,1,120,1],["upper","Highest removed low harmonic",1,1,4,1],
    ["sample","Native receiver sample",Math.floor(src.acquisition_shape[3]/2),0,src.acquisition_shape[3]-1,1],
    ["maximum","Independent tolerance",current.id==="tracked-return"?.15:current.id==="motion"?1.8:3.7,.002,20,.001],
    ["probability","Central uncertainty probability",.95,.5,.999,.001],
  ])if(current.controls.includes(name)) form.push(field(label,name,"number",old[name]??initial,{min,max,step}));
  if(current.controls.includes("uncertainty_mode"))
    form.push(select("Mass uncertainty scope","uncertainty_mode",[["all observable cells","All observable cells"],["positive material only","Positive material only"]],old.uncertainty_mode));
  if(current.controls.includes("point_mm")){
    const xy=old.point_mm||[0,0];
    form.push(grouped(field("Survey x (mm)","x","number",xy[0],{step:"any"}),field("Survey y (mm)","y","number",xy[1],{step:"any"})));
  }
  for(const name of current.controls)if(name in jsonChoices){
    let default_ = old[name];
    if(name==="sites"&&default_===undefined)default_=[
      {position_mm:[-2.25,-1.7],material_id:src.material_references[0].id},
      {position_mm:[-.90,-1.7],material_id:src.material_references[0].id},
    ];
    if(name==="placements"&&default_===undefined) default_=[
      {material:"slow-stock",position_mm:[-2.25,-1.7333333333333334],mass_mg:.29},
      {material:"slow-stock",position_mm:[-.90,-1.7333333333333334],mass_mg:.20},
      {material:"slow-stock",position_mm:[-.90,2.6],mass_mg:.18},
      {material:"fast-stock",position_mm:[2.7,1.7333333333333334],mass_mg:.21},
      {material:"fast-stock",position_mm:[1.8,2.6],mass_mg:.087},
      {material:"fast-stock",position_mm:[.45,.8666666666666667],mass_mg:.062},
    ];
    form.push(jsonField(name,default_));
  }
  if(current.id==="mass")form.push(seatLedgerControls(old.field_seat?old.field_seat:{}));
  byId("settings-body").replaceChildren(...form);
}
function getInput(){
  const result={}, mode=selected();
  for(const name of mode.controls){
    if(name==="point_mm"){result[name]=[Number(byId("set-x").value),Number(byId("set-y").value)];continue;}
    const value=byId("set-"+name)?.value;
    if(value===undefined||value.trim()==="")continue;
    if(name in jsonChoices){
      try{result[name]=JSON.parse(value);}catch{throw Error(`${jsonChoices[name][0]} needs valid JSON.`);}
    }else if(["row","through","inverse_cap","frame","point_radius","phase_limit_deg","minimum","upper","sample","maximum","probability"].includes(name))result[name]=Number(value);
    else result[name]=value;
  }
  if(active.mode==="mass"){
    const ledger=readSeatLedger();
    if(ledger!==undefined)result.field_seat=ledger;
  }
  return result;
}
function modes(){
  for(const [where,list] of [["core-modes",active.catalog.filter(x=>!x.extra)],["supplemental",active.catalog.filter(x=>x.extra)]]){
    byId(where).replaceChildren(...list.map(one=>{
      const b=control("",()=>switchMode(one.id),"mode");b.append(text("span",modeGlyphs[one.id]||"·","mode-icon"),text("span",one.label));
      if(one.id===active.mode)b.setAttribute("aria-current","true");
      return b;
    }));
  }
}
function waiting(caption){
  byId("physical-display").replaceChildren(text("div",caption,"waiting"));
  byId("physical-foot").hidden=true;
  byId("layer-control").hidden=true;
  byId("result-actions").replaceChildren();
  byId("reports").replaceChildren();
  byId("measured-checks").replaceChildren(text("p",caption));
}
function switchMode(id){
  if(active.busy)return;
  active.mode=id;active.layer=null;active.view=null;
  if(location.pathname.startsWith("/retained/"))history.replaceState(null,"","/");
  modes();drawControls();waiting("Choose settings and run the measurement.");
}
async function operate(event){
  event?.preventDefault();
  if(active.busy||!active.source)return;
  try{
    const mode=selected(),second=byId("set-secondary")?.value||null;
    if(mode.independent_return&&!second)throw Error("Open a separately measured return before calculation.");
    const settings=getInput();
    active.busy=true;byId("measure").disabled=true;
    byId("measure").textContent="Measuring…";
    const outcome=await post("/api/measure",{operation:mode.id,primary:active.source.archive_id,secondary:second,settings});
    show(outcome);
  }catch(error){notify(error.message);if(!active.view)waiting(error.message);}
  finally{active.busy=false;byId("measure").disabled=false;byId("measure").textContent="Run measurement";}
}
function layers(data){
  const maps={};
  for(const [name,value] of Object.entries(data))if(value&&typeof value==="object"&&Array.isArray(value.support)&&(Array.isArray(value.image)||Array.isArray(value.values)))maps[name]=value;
  for(const collection of ["images","actual_point_responses","actual_physical_seat_ledger"])for(const [name,value] of Object.entries(data[collection]||{}))
    if(value&&typeof value==="object"&&Array.isArray(value.image)&&Array.isArray(value.support))maps[collection==="actual_physical_seat_ledger"?"seat_ledger_image":name]=value;
  return maps;
}
function colorat(value,palette){
  const fraction=Math.max(0,Math.min(1,value))*(palette.length-1);
  const bin=Math.floor(fraction),next=Math.min(palette.length-1,bin+1);
  return palette[bin].map((each,index)=>Math.round(each+(palette[next][index]-each)*(fraction-bin)));
}
function mapCanvas(data,name){
  const canvas=text("canvas");canvas.width=884;canvas.height=625;
  canvas.setAttribute("role","img");canvas.setAttribute("aria-label",optionLabel(name)+" with actual measured support");
  const c=canvas.getContext("2d");
  const values=data.image||data.values,mask=data.support,w=values[0].length,h=values.length;
  const physical=Array.isArray(data.x_mm)&&Array.isArray(data.y_mm);
  const x=data.x_mm||Array.from({length:w},(_,i)=>i),y=data.y_mm||data.row_station_mm||Array.from({length:h},(_,i)=>i);
  const reverseY=(physical||Array.isArray(data.row_station_mm))&&y[0]<y.at(-1),reverseX=physical&&x[0]>x.at(-1);
  const minX=Math.min(...x),maxX=Math.max(...x),minY=Math.min(...y),maxY=Math.max(...y);
  const samples=[];
  for(let j=0;j<h;j++)for(let i=0;i<w;i++)if(mask[j][i])samples.push(values[j][i]);
  samples.sort((a,b)=>a-b);
  let low=samples[Math.floor(samples.length*.01)]??0,high=samples[Math.min(samples.length-1,Math.floor(samples.length*.998))]??1;
  const palette=low<0?signed:positive;
  if(palette===signed){const span=Math.max(1e-10,Math.abs(low),Math.abs(high));low=-span;high=span;}
  if(high<=low)high=low+1e-8;
  const ratio=physical?(maxX-minX)/Math.max(maxY-minY,1e-6):1.6;
  const width=Math.min(626,515*ratio),height=Math.min(515,width/ratio);
  const left=75+(626-width)/2,top=25+(515-height)/2;
  c.fillStyle="#ecf0fd";c.fillRect(0,0,884,625);
  c.fillStyle="#dce4f5";c.fillRect(left,top,width,height);
  const pixels=text("canvas");pixels.width=w;pixels.height=h;
  const t=pixels.getContext("2d"),raw=t.createImageData(w,h);
  for(let j=0;j<h;j++)for(let i=0;i<w;i++)if(mask[j][i]){
    const pos=4*((reverseY?h-1-j:j)*w+(reverseX?w-1-i:i));
    const rgb=colorat((values[j][i]-low)/(high-low),palette);
    for(let k=0;k<3;k++)raw.data[pos+k]=rgb[k];
    raw.data[pos+3]=255;
  }
  t.putImageData(raw,0,0);c.imageSmoothingEnabled=false;c.drawImage(pixels,left,top,width,height);
  c.strokeStyle="#7c92b3";c.strokeRect(left,top,width,height);
  c.font="13px ui-monospace, monospace";c.fillStyle="#3b5077";c.textAlign="center";
  for(let i=0;i<=4;i++){
    const f=i/4,xx=left+width*f,yy=top+height*(1-f);
    c.fillText(displayNumber(physical?minX+(maxX-minX)*f:(w-1)*f,2),xx,top+height+19);
    c.textAlign="right";c.fillText(displayNumber(physical||data.row_station_mm?minY+(maxY-minY)*f:(h-1)*f,2),left-7,yy+3);c.textAlign="center";
    c.beginPath();c.moveTo(xx,top+height);c.lineTo(xx,top+height+6);c.moveTo(left-5,yy);c.lineTo(left,yy);c.stroke();
  }
  c.fillStyle="#40547f";c.font="bold 15px system-ui";
  c.fillText(physical?"Survey x (mm)":"Sample in the physical drive cycle",left+width/2,top+height+47);
  c.save();c.translate(26,top+height/2);c.rotate(-Math.PI/2);c.fillText(physical||data.row_station_mm?"Survey row y (mm)":"Native row",0,0);c.restore();
  for(let j=0;j<=height;j++){
    const rgb=colorat(1-j/height,palette);c.fillStyle=`rgb(${rgb.join(",")})`;c.fillRect(732,top+j,20,2);
  }
  c.textAlign="left";c.font="13px ui-monospace, monospace";c.fillStyle="#40547f";
  for(let j=0;j<=4;j++)c.fillText(displayNumber(high-j*(high-low)/4),762,top+j*height/4+5);
  canvas.addEventListener("pointermove",event=>{
    const layout=canvas.getBoundingClientRect(),xx=(event.clientX-layout.left)*canvas.width/layout.width,yy=(event.clientY-layout.top)*canvas.height/layout.height;
    if(xx<left||xx>=left+width||yy<top||yy>=top+height)return;
    const col=Math.floor((xx-left)/width*w),row=Math.floor((yy-top)/height*h),i=reverseX?w-1-col:col,j=reverseY?h-1-row:row;
    byId("point-readout").textContent=`${displayNumber(x[i],2)}, ${displayNumber(y[j],2)} · ${mask[j][i]?displayNumber(values[j][i],6):"no original support"}`;
  });
  return canvas;
}
function waveCanvas(series,mode="line"){
  const panel=text("canvas");panel.width=884;panel.height=470;
  panel.setAttribute("role","img");panel.setAttribute("aria-label","Independently measured harmonic or time waveform");
  const c=panel.getContext("2d");c.fillStyle="#f4f6ff";c.fillRect(0,0,884,470);
  const physical=series.flatMap(row=>row.values.filter(value=>Number.isFinite(value)));
  if(!physical.length)return panel;
  const minimum=Math.min(...physical),maximum=Math.max(...physical);
  const left=87,top=40,width=723,height=345;
  c.strokeStyle="#a7b6d4";c.strokeRect(left,top,width,height);
  c.textAlign="right";c.fillStyle="#4d5e81";c.font="12px ui-monospace, monospace";
  for(let i=0;i<=4;i++)c.fillText(displayNumber(maximum-(maximum-minimum)*i/4),left-8,top+height*i/4+4);
  const colors=["#244fae","#a76dba","#119599"];
  for(const [k,row] of series.entries()){
    const maximumTime=Math.max(row.values.length-1,1);
    c.strokeStyle=colors[k%colors.length];c.fillStyle=colors[k%colors.length];c.lineWidth=2.3;c.beginPath();
    let pending=true;
    for(const [i,value] of row.values.entries()){
      if(!Number.isFinite(value)){pending=true;continue;}
      const x=left+width*i/maximumTime,y=top+height*(maximum-value)/Math.max(maximum-minimum,1e-12);
      if(mode==="bars")c.fillRect(x-2,y,5,Math.max(1,top+height-y));
      else if(pending)c.moveTo(x,y);
      else c.lineTo(x,y);
      pending=false;
    }
    if(mode!=="bars")c.stroke();
    c.fillText(row.title,left+(k+1)*227,top+height+31);
  }
  return panel;
}
function table(label,heading,rows){
  const view=text("div",null,"report-card"),sheet=text("table"),header=text("thead"),mark=text("tr"),body=text("tbody");
  heading.forEach(metric=>mark.append(text("th",metric)));header.append(mark);
  rows.forEach(values=>{const row=text("tr");values.forEach(value=>row.append(text("td",displayNumber(value,6))));body.append(row);});
  sheet.append(header,body);view.append(text("h3",label),sheet);return view;
}
function statusGlyph(status){
  if(status==="signed"||status==="return recheck qualified")return "✓";
  if(String(status).startsWith("rejected"))return "✗";
  return "◔";
}
function seatLedgerCard(q){
  const ledger=q.actual_physical_seat_ledger;
  if(!ledger)return null;
  const card=text("div",null,"report-card seat-card");
  card.append(text("h3","Actual physical seat ledger"));
  const scope=ledger.shift_signable_scope;
  card.append(text("p",`Locked track: ${ledger.locked_calibration_track} · opposite seat owed: ${ledger.opposite_track_owed}`,
    "seat-scope"));
  card.append(text("p",`Fully signed this shift: ${scope.fully_signed_seats.join(", ")||"none"}`
    +(scope.pending_owed_items.length?` · pending: ${scope.pending_owed_items.map(x=>x.seat).join(", ")}`:"")
    +(scope.rejected_items.length?` · rejected: ${scope.rejected_items.map(x=>x.seat).join(", ")}`:"")));
  const appRows=Object.entries(ledger.apparent_seat_measurements).map(([side,v])=>
    [side,v.apparent_x_mm,v.apparent_mass_mg,v.peak_cell_x_mm,v.contributing_cell_count]);
  card.append(table("Apparent seat positions and mass (native map)",
    ["Seat","Apparent x (mm)","Apparent mass (mg)","Peak cell x (mm)","Cells"],appRows));
  const phys=[];
  for(const side of ["west","east"]){
    const row=ledger.physical_seat_ledger[side];
    if(row.physical_x_interval_mm){
      phys.push([`${side} ${statusGlyph(row.status)}`,row.physical_x_interval_mm,row.seat_position_limit_mm,
        row.seat_position_qualified,row.physical_mass_interval_mg,row.minimum_physical_mass_mg,row.physical_mass_qualified,
        row.observed_off_axis_residual_mean_mT.toFixed(4),row.supporting_track_id.slice(-8)]);
    }else{
      phys.push([`${side} ${statusGlyph(row.status)}`,"—","—","—","—","—","—",
        row.observed_off_axis_residual_mean_mT?.toFixed(4)??"—",row.decision_reason||row.status]);
    }
  }
  card.append(table("Physical seat recovery from the locked Hall track",
    ["Seat","Physical x interval (mm)","x limit","x ok","Physical mass interval (mg)","min mass","mass ok","residual mean (mT)","track"],phys));
  const svc=Object.entries(ledger.service_excitation).map(([side,v])=>
    [`${side} ${statusGlyph(v.status)}`,v.native_scan_id?v.native_scan_id.slice(-6):"—",
     v.window_supported_samples??"—",v.signed_window_field_mT??"—",v.required_signed_field_mT??"—",
     v.independent_open_zero_mean_code??"—",v.decision_reason||v.status]);
  card.append(table("Service excitation signed field (work-card window, own zero code)",
    ["Seat","Scan","Window n","Field (mT)","Required (mT)","Zero mean (code)","Decision"],svc));
  if(ledger.track_comparison){
    const rows=Object.values(ledger.track_comparison.both_tracks_evaluated_separately).map(v=>{
      const e=v.evaluation;
      return [v.seat,v.available?(e.physical_x_interval_mm?.map(x=>x.toFixed(3)).join(" to ")):"—",
        v.available?e.status:v.reason];
    });
    card.append(table("Same-plate two-track comparison (only the locked track signs)",
      ["Track","Physical x interval (mm)","Status"],rows));
  }
  const rr=ledger.same_plate_return_recheck;
  if(rr){
    const rows=Object.values(rr.per_seat_recheck).map(v=>
      [v.seat,v.return_apparent_x_mm,v.apparent_x_difference_mm,v.apparent_position_qualified,
       v.return_apparent_mass_mg,v.apparent_mass_difference_mg,v.apparent_mass_qualified,
       v.physical_recheck.status,v.service_excitation_recheck.status,
       statusGlyph(v.return_seat_qualified?"signed":"pending")]);
    card.append(table(`Independent return recheck · ${rr.return_visit}`,
      ["Seat","Return x (mm)","Δx (mm)","x ok","Return mass (mg)","Δmass (mg)","mass ok","Physical","Service","Final"],rows));
  }
  return card;
}
function detailed(q){
  const pieces=[];
  if(q.actual_physical_seat_ledger)pieces.push(seatLedgerCard(q));
  if(q.inferred_mass_and_features)pieces.push(table("Recovered material",["Material","Total mass (mg)","Peak cells","Qualified cells"],
    q.inferred_mass_and_features.map(m=>[m.physical_material.material_id,m.recovered_total_mass_mg,m.potential_detected_peaks.length,m.qualified_image_cells])));
  if(q.row_validations)pieces.push(table("Independent Hall validation",["Survey y (mm)","Usable receiver samples","Observed error (mm)","State"],
    q.row_validations.map(r=>[r.survey_station_mm,r.receiver_position_support,r.held_probe_residual_RMS_mm,r.decision])));
  if(q.phasors)pieces.push(table("Coil harmonic readings",["Harmonic","Hz","Amplitude (µV)","Phase (°)"],
    q.phasors.map(r=>[r.harmonic,r.actual_hz,r.magnitude,r.signed_phase_deg])));
  if(q.independent_held_receipts)pieces.push(table("Independent material reference traces",["Sweep","Coil","RMS (µV)","Noise units"],
    q.independent_held_receipts.map(r=>[r.scope_id,r.receiver,r.true_RMS_uv,r.withheld_noise_ratio])));
  if(q.fully_independent_frequency_checks)pieces.push(table("Held specimen frequencies",["Actual Hz","Observed pickup rows","RMS (µV)","Noise units"],
    q.fully_independent_frequency_checks.map(r=>[r.physical_band.frequency_hz,r.true_physical_receiver_rows,r["real_RMS_µV"],r.noise_scaled_RMS])));
  if(q.independent_cross_predictions)pieces.push(table("Cross-visit held prediction",["Original material source","Independent target","RMS (µV)","Qualified"],
    q.independent_cross_predictions.map(r=>[r.from_material_image_archive,r.other_independent_held_archive,r.measured_RMS_uv_max,r.pass])));
  if(q.native_station_pairs)pieces.push(table("Independent stage positions",["Physical y (mm)","RMS (mm)","Mean x/y shift (mm)","Qualified"],q.native_station_pairs.map(row=>[row.actual_y_mm,row.track_rms_difference_mm,row.measured_xy_mean_difference_mm,row.authority_at_requested_limit])));
  if(q.image_sigma_statistics)pieces.push(table("Local coil-noise uncertainty",["Material","Mean σ (mg)","Max σ (mg)","Observed cells"],q.image_sigma_statistics.map(row=>[row.id,row.mean_local_sigma_mg,row.maximum_local_sigma_mg,row.current_supported_cell_count])));
  if(q.source_line)pieces.push(table("Original pickup samples",["Clock (s)","Signed ADC","After independent blank (µV)","Source support"],
    q.source_line.original_adc_codes.slice(0,16).map((r,i)=>[q.source_line.physical_receiver_time_s[i],r,q.source_line.usable_signal_after_blank_uv[i],q.source_line.original_support[i]])));
  return pieces;
}
function checks(q){
  const used=[];
  const rows=[
    ["Actual drive (Hz)",q.physical_band?.frequency_hz??q.received_frequency?.frequency_hz??q.active_frequency?.frequency_hz??q.actual_fundamental_hz??q.frequency_hz],
    ["Supported path readings",q.physically_supported_path_points],["Hall fit error (mm)",q.selected_physical_line?.held_probe_residual_RMS_mm],
    ["Independent harmonic RMS (µV)",q.actual_held_rms],["Blank interference (µV)",q.selected_native_blank?.blank_record?.direct_feedthrough_fundamental_uv],
    ["Material relaxation (µs)",q.material?.verified_relaxation_us],["Material reference qualified",q.qualified],
    ["Directly measured grid cells",q.summary?.covered_cells],["Recovered waveform rows",q.actual_coil_time_replay?.length],
    ["Reconstructed mass (mg)",q.physical_total_mass_mg],["Mass held trace passed",q.separately_observed_bands?.[0]?.qualification],
    ["Physical returns",q.qualification],["Shared image cells",q.shared_cell_count],["Joint physical area (mm²)",q.jointly_sampled_area_mm2],
    ["Independent camera marks",q.camera_qualified_survey_mark_count],["Peak resolution width (mm)",q.imaged_single_site_response?.half_amplitude_width_x_mm],
    ["Timed magnetic-zero crossings",q.supported_geometric_center_crossings?.length],["Mean independent pickup agreement",q.receiver_pair_measurements?.[0]?.native_time_waveform_correlation],
    ["Common reference qualified",q.independent_frequency_qualification],
    ["Matched reference qualified",q.admitted_with_independent_current_material_readback],
    ["Noise-scaled held phase error",q.joint_harmonic_held_error_sigma_max],
    ["Supported acquisition fraction",q.actual_independently_observed_usable_fraction],
    ["Independent track agrees",q.acquisition_drive_registration_consistent],
    ["Native voltage residual (µV)",q.active_actual_qualification?.raw_rms_uv],
    ["Field position (mm)",q.active_x_y_field_zero_mm],["Independent waveform coverage",q.measured_spatial_fraction],
    ["Local physical uncertainty multiplier",q.residual_uncertainty_multiplier],
  ];
  for(const [name,value] of rows)if(value!==undefined&&value!==null){
    const row=text("div",null,"check");row.append(text("span",name),text("b",displayNumber(value)));used.push(row);
  }
  return used.length?used:[text("p","Read the complete measured receipt below.")];
}
function presentation(){
  const report=active.view.measurement,options=layers(report),candidate=Object.keys(options);
  if(candidate.length){
    if(!candidate.includes(active.layer))active.layer=candidate.includes(selected().selected_layer)?selected().selected_layer:candidate[0];
    const layer=options[active.layer],menu=byId("layer-selector");
    menu.replaceChildren(...candidate.map(name=>{const opt=text("option",optionLabel(name));opt.value=name;return opt;}));
    menu.value=active.layer;byId("layer-control").hidden=candidate.length<=1;
    byId("physical-display").replaceChildren(mapCanvas(layer,active.layer));
    byId("physical-foot").hidden=false;byId("layer-unit").textContent=layer.unit||"";
    byId("point-readout").textContent="Hover to read supported original coordinates.";
  }else{
    active.layer=null;byId("layer-control").hidden=true;byId("physical-foot").hidden=true;
    let plots=[];
    if(report.phasors)plots=[{title:"Actual harmonic magnitude (µV)",values:report.phasors.map(item=>item.magnitude)}];
    else if(report.independent_held_receipts)plots=[{title:"Independent held traces (µV)",values:report.independent_held_receipts.map(item=>item.true_RMS_uv)}];
    else if(report.actual_voltage)plots=[{title:"Recorded induction (µV)",values:report.actual_voltage.raw_supported},
      {title:"Conditioned waveform (µV)",values:report.actual_voltage.temporally_conditioned_uv}];
    byId("physical-display").replaceChildren(plots.length?waveCanvas(plots,report.phasors||report.independent_held_receipts?"bars":"line"):
      text("div","Read the measured checks and retained original evidence.","waiting"));
  }
}
function actionBar(){
  const base="/api/findings/"+active.view.record.id;
  const map=layers(active.view.measurement)[active.layer];
  const supported=map&&Array.isArray(map.x_mm)&&Array.isArray(map.y_mm);
  const url=supported?"?layer="+encodeURIComponent(active.layer):"";
  const actions=[download("Measurement JSON",base+"/measurement.json")];
  if(supported)actions.push(download("Map PNG",base+"/map.png"+url),download("Coordinate CSV",base+"/map.csv"+url));
  actions.push(text("span",null,"flex"));
  if(active.view.record.saved){
    actions.push(download("Evidence ZIP",base+"/evidence.zip"+url),control("Recalculate",recalculate));
  }else actions.push(control("Save result",()=>{
    byId("record-name").value=selected().label+" · "+active.source.native_visit;
    byId("record-notes").value="";byId("save-dialog").showModal();byId("record-name").select();
  },"primary"));
  byId("result-actions").replaceChildren(...actions);
}
function show(report){
  active.view=report;active.layer=null;presentation();actionBar();byId("measured-checks").replaceChildren(...checks(report.measurement));
  const receipt=text("details",null,"report-card"),json=text("pre");
  const full=text("details",null,"report-card"),raw=text("pre");
  full.append(text("summary","Full numerical report"),raw);
  full.addEventListener("toggle",()=>{if(full.open)raw.textContent=JSON.stringify(report.measurement,null,2);});
  receipt.append(text("summary","Original source identities and measured receipt"),json);
  receipt.addEventListener("toggle",()=>{
    if(receipt.open)json.textContent=JSON.stringify({request:report.request,record:report.record,originals:report.measurement.originals},null,2);
  });
  byId("reports").replaceChildren(...detailed(report.measurement),receipt,full);
}
async function save(event){
  event.preventDefault();
  try{
    const id=active.view.record.id;
    active.view=await post(`/api/findings/${id}/save`,{name:byId("record-name").value,notes:byId("record-notes").value});
    byId("save-dialog").close();actionBar();history.replaceState(null,"","/retained/"+id);
    notify("Finding saved with its exact original acquisitions.");
  }catch(error){notify(error.message);}
}
async function recalculate(){
  if(active.busy)return;
  active.busy=true;
  try{
    const outcome=await post("/api/findings/"+active.view.record.id+"/recalculate");
    const last=active.layer;
    show(outcome);
    if(last){active.layer=last;presentation();actionBar();}
    notify(outcome.verification.identical?"Recalculated from original captures · identical digest.":"Recalculation produced a different evidence digest.");
  }catch(error){notify(error.message);}finally{active.busy=false;}
}
async function reopen(id){
  const result=await api("/api/findings/"+id);
  active.source=await stored(result.record.source_ids[0]);active.mode=result.record.operation;
  showStudy();modes();drawControls(result.request.settings,result.request.secondary);show(result);
  history.replaceState(null,"","/retained/"+id);
}
async function browseFindings(){
  try{
    const rows=(await api("/api/findings")).findings;
    byId("retained").replaceChildren(...(rows.length?rows.map(row=>{
      const b=control(row.label,async()=>{try{await reopen(row.identity);byId("findings-dialog").close();}catch(error){notify(error.message);}},"original-item");
      b.append(text("small",row.saved_utc+" · "+row.receipt_hash.slice(0,13)));return b;
    }):[text("p","No saved measurements yet.")]));
    byId("findings-dialog").showModal();
  }catch(error){notify(error.message);}
}
async function navigateOriginal(source){
  active.source=source;
  byId("originals-dialog").close();
  showStudy();switchMode("mass");await operate();
}
async function browseOriginals(){
  try{
    await sourceList();
    byId("example-list").replaceChildren(...active.names.map(item=>control(item.title,async()=>{
      try{await navigateOriginal(await example(item.key));}catch(error){notify(error.message);}
    },"original-item")));
    byId("original-list").replaceChildren(...active.store.map(item=>{
      const b=control(item.title,async()=>{try{await navigateOriginal(await stored(item.identity));}catch(error){notify(error.message);}},"original-item");
      b.append(text("small",item.visit+" · "+item.original_hash.slice(0,13)));return b;
    }));
    byId("originals-dialog").showModal();
  }catch(error){notify(error.message);}
}
async function importOriginal(event){
  const input=event.target,file=input.files[0];if(!file)return;
  try{
    const form=new FormData();form.append("source",file);
    const response=await api("/api/originals",{method:"POST",body:form});
    active.cache.set(response.source.archive_id,response.source);await sourceList();await navigateOriginal(response.source);
  }catch(error){notify(error.message);}finally{input.value="";}
}
async function importExchange(event){
  const input=event.target,file=input.files[0];if(!file)return;
  const output=byId("exchange-report");
  try{
    const form=new FormData();form.append("bundle",file);
    if(byId("replay-exchange").checked)form.append("restore","yes");
    output.textContent="Checking bytes and physical axes…";
    const response=await api("/api/bundles/verify",{method:"POST",body:form});
    output.textContent=JSON.stringify({digest:response.exchange_sha256,measurement:response.measured_record.id,
      physical_support:response.exact_numeric_image?.supported_native_pixels,restore:response.restore},null,2);
    await sourceList();
  }catch(error){output.textContent=error.message;}finally{input.value="";}
}
async function importFieldSeat(event){
  const input=event.target,file=input.files[0];if(!file)return;
  try{
    const form=new FormData();form.append("source",file);
    const response=await api("/api/field-seats",{method:"POST",body:form});
    await fieldSeatList();notify("Retained independent Hall original: "+response.field_seat.field_seat_id);
  }catch(error){notify(error.message);}finally{input.value="";}
}
async function begin(){
  byId("open-originals").addEventListener("click",browseOriginals);
  byId("open-findings").addEventListener("click",browseFindings);
  byId("upload-source").addEventListener("change",importOriginal);byId("upload-evidence").addEventListener("change",importExchange);
  byId("upload-field-seat").addEventListener("change",importFieldSeat);
  byId("settings-form").addEventListener("submit",operate);byId("save-form").addEventListener("submit",save);
  byId("layer-selector").addEventListener("change",event=>{active.layer=event.target.value;presentation();actionBar();});
  try{
    const app=await api("/api/desk");active.names=app.examples;
    active.catalog=[...app.views.core,...app.views.additional.map(x=>({...x,extra:true}))];
    await sourceList();await fieldSeatList();
    const deep=location.pathname.match(/^\/retained\/(capture-[a-f0-9]{32})$/);
    if(deep)await reopen(deep[1]);
    else{active.source=await example("bench-sheet");showStudy();modes();drawControls();await operate();}
  }catch(error){waiting(error.message);notify(error.message);}
}
begin();
